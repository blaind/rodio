use std::cmp;
use std::time::Duration;

use super::SeekError;
use crate::common::{ChannelCount, SampleRate};
use crate::conversions::{ChannelCountConverter, SampleRateConverter};
use crate::Source;

/// An iterator that reads from a `Source` and converts the samples to a
/// specific type, sample-rate and channels count.
///
/// It implements `Source` as well, but all the data is guaranteed to be in a
/// single span whose channels and samples rate have been passed to `new`.
#[derive(Clone)]
pub struct UniformSourceIterator<I>
where
    I: Source,
{
    inner: Option<ChannelCountConverter<SampleRateConverter<Take<I>>>>,
    target_channels: ChannelCount,
    target_sample_rate: SampleRate,
    total_duration: Option<Duration>,
}

impl<I> UniformSourceIterator<I>
where
    I: Source,
{
    /// Wrap a `Source` and lazily convert its samples to a specific type,
    /// sample-rate and channels count.
    #[inline]
    pub fn new(
        input: I,
        target_channels: ChannelCount,
        target_sample_rate: SampleRate,
    ) -> UniformSourceIterator<I> {
        let total_duration = input.total_duration();
        let input = UniformSourceIterator::bootstrap(input, target_channels, target_sample_rate);

        UniformSourceIterator {
            inner: Some(input),
            target_channels,
            target_sample_rate,
            total_duration,
        }
    }

    #[inline]
    fn bootstrap(
        input: I,
        target_channels: ChannelCount,
        target_sample_rate: SampleRate,
    ) -> ChannelCountConverter<SampleRateConverter<Take<I>>> {
        let from_channels = input.channels();
        let from_sample_rate = input.sample_rate();

        // Limit the span length to something reasonable. A span always ends between two frames,
        // because the converters start with the first channel again after it. Some sources report
        // a length that ends inside of a frame.
        let span_len = input
            .current_span_len()
            .map(|x| x.min(32768).next_multiple_of(from_channels.get() as usize));

        let input = Take {
            iter: input,
            n: span_len,
        };
        let input =
            SampleRateConverter::new(input, from_sample_rate, target_sample_rate, from_channels);
        ChannelCountConverter::new(input, from_channels, target_channels)
    }
}

impl<I> Iterator for UniformSourceIterator<I>
where
    I: Source,
{
    type Item = I::Item;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if let Some(value) = self.inner.as_mut().unwrap().next() {
            return Some(value);
        }

        let input = self.inner.take().unwrap().into_inner().into_inner().iter;

        let mut input =
            UniformSourceIterator::bootstrap(input, self.target_channels, self.target_sample_rate);

        let value = input.next();
        self.inner = Some(input);
        value
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.inner.as_ref().unwrap().size_hint().0, None)
    }
}

impl<I> Source for UniformSourceIterator<I>
where
    I: Iterator + Source,
{
    #[inline]
    fn current_span_len(&self) -> Option<usize> {
        None
    }

    #[inline]
    fn channels(&self) -> ChannelCount {
        self.target_channels
    }

    #[inline]
    fn sample_rate(&self) -> SampleRate {
        self.target_sample_rate
    }

    #[inline]
    fn total_duration(&self) -> Option<Duration> {
        self.total_duration
    }

    #[inline]
    fn try_seek(&mut self, pos: Duration) -> Result<(), SeekError> {
        if let Some(input) = self.inner.as_mut() {
            input.inner_mut().inner_mut().inner_mut().try_seek(pos)
        } else {
            Ok(())
        }
    }
}

#[derive(Clone, Debug)]
struct Take<I> {
    iter: I,
    n: Option<usize>,
}

impl<I> Take<I> {
    #[inline]
    pub fn inner_mut(&mut self) -> &mut I {
        &mut self.iter
    }
}

impl<I> Iterator for Take<I>
where
    I: Iterator,
{
    type Item = <I as Iterator>::Item;

    #[inline]
    fn next(&mut self) -> Option<<I as Iterator>::Item> {
        if let Some(n) = &mut self.n {
            if *n != 0 {
                *n -= 1;
                self.iter.next()
            } else {
                None
            }
        } else {
            self.iter.next()
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        if let Some(n) = self.n {
            let (lower, upper) = self.iter.size_hint();

            let lower = cmp::min(lower, n);

            let upper = match upper {
                Some(x) if x < n => Some(x),
                _ => Some(n),
            };

            (lower, upper)
        } else {
            self.iter.size_hint()
        }
    }
}

impl<I> ExactSizeIterator for Take<I> where I: ExactSizeIterator {}

#[cfg(test)]
mod tests {
    use super::UniformSourceIterator;
    use crate::buffer::SamplesBuffer;
    use crate::math::nz;
    use crate::queue::queue;
    use crate::{ChannelCount, Sample, SampleRate, Source};
    use std::time::Duration;

    const RATES: [(SampleRate, SampleRate); 4] = [
        (nz!(8000), nz!(48000)),
        (nz!(44100), nz!(48000)),
        (nz!(48000), nz!(44100)),
        (nz!(48000), nz!(48000)),
    ];

    /// The first two channels of a clip after the conversion. Each channel has a level of its own.
    fn converted(
        channels: ChannelCount,
        rate: SampleRate,
        target: SampleRate,
        duration: Duration,
    ) -> Vec<Sample> {
        let frame = (1..=channels.get()).map(Sample::from);
        let samples: Vec<_> = frame.collect::<Vec<_>>().repeat(rate.get() as usize);
        let (input, queue) = queue(false);
        input.append(SamplesBuffer::new(channels, rate, samples).take_duration(duration));
        UniformSourceIterator::new(queue, nz!(2), target).collect()
    }

    #[test]
    fn channels_keep_their_place() {
        for (rate, target) in RATES {
            for channels in [nz!(2), nz!(3), nz!(6)] {
                for millis in [10, 33, 100, 333, 500, 990] {
                    let duration = Duration::from_millis(millis);
                    let output = converted(channels, rate, target, duration);
                    // The clip can end inside of a frame, which is filled with silence.
                    let whole = output.len().saturating_sub(2 * 8);
                    let wrong = output[..whole]
                        .chunks(2)
                        .filter(|frame| **frame != [1.0, 2.0]);
                    assert_eq!(
                        wrong.count(),
                        0,
                        "{channels} channels, {millis} ms, {rate} to {target} Hz"
                    );
                }
            }
        }
    }
}

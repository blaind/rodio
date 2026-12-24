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
    // The converters for the format that the input has now. They are made with the first sample,
    // because a queue does not know its format before.
    inner: Option<ChannelCountConverter<SampleRateConverter<SameFormat<I>>>>,
    pending: Option<I>,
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

        UniformSourceIterator {
            inner: None,
            pending: Some(input),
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
    ) -> ChannelCountConverter<SampleRateConverter<SameFormat<I>>> {
        let from_channels = input.channels();
        let from_sample_rate = input.sample_rate();

        let input = SameFormat {
            iter: input,
            channels: from_channels,
            sample_rate: from_sample_rate,
            left_in_frame: 0,
            changed: false,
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
        loop {
            if let Some(value) = self.inner.as_mut().and_then(|inner| inner.next()) {
                return Some(value);
            }

            let (input, ended) = match self.inner.take() {
                Some(inner) => {
                    let input = inner.into_inner().into_inner();
                    (input.iter, !input.changed)
                }
                None => (self.pending.take()?, false),
            };

            self.inner = Some(UniformSourceIterator::bootstrap(
                input,
                self.target_channels,
                self.target_sample_rate,
            ));
            if ended {
                return None;
            }
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let inner = self.inner.as_ref().map(|inner| inner.size_hint().0);
        let pending = self.pending.as_ref().map(|pending| pending.size_hint().0);
        (inner.or(pending).unwrap_or(0), None)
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
        } else if let Some(pending) = self.pending.as_mut() {
            pending.try_seek(pos)
        } else {
            Ok(())
        }
    }
}

/// Reads whole frames while the source keeps its format.
///
/// The format is checked before each frame and not only where a span ends. `Speed` changes the
/// sample rate at any time, and not every source reports its spans, or reports them correctly.
#[derive(Clone, Debug)]
struct SameFormat<I> {
    iter: I,
    channels: ChannelCount,
    sample_rate: SampleRate,
    left_in_frame: u16,
    // The source goes on in another format, with the first channel.
    changed: bool,
}

impl<I> SameFormat<I> {
    #[inline]
    pub fn inner_mut(&mut self) -> &mut I {
        &mut self.iter
    }
}

impl<I> Iterator for SameFormat<I>
where
    I: Source,
{
    type Item = <I as Iterator>::Item;

    #[inline]
    fn next(&mut self) -> Option<<I as Iterator>::Item> {
        if self.left_in_frame == 0 {
            self.changed = self.changed
                || self.iter.channels() != self.channels
                || self.iter.sample_rate() != self.sample_rate;
            if self.changed {
                return None;
            }
            self.left_in_frame = self.channels.get();
        }
        self.left_in_frame -= 1;
        self.iter.next()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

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

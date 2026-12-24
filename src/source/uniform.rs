use std::time::Duration;

use super::SeekError;
use crate::common::{ChannelCount, SampleRate};
use crate::conversions::{ChannelCountConverter, SampleRateConverter};
use crate::Source;

/// A source is asked for its format again after this number of frames, or earlier if its span ends.
pub(crate) const FRAMES_BETWEEN_CHECKS: usize = 32;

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
    // The converters for the channels that the input has now. They are made with the first sample,
    // because a queue does not know its format before.
    inner: Option<ChannelCountConverter<SampleRateConverter<SameChannels<I>>>>,
    pending: Option<I>,
    // How many samples of the current output frame are still to come.
    left_in_frame: u16,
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
            left_in_frame: 0,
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
    ) -> ChannelCountConverter<SampleRateConverter<SameChannels<I>>> {
        let from_channels = input.channels();
        let from_sample_rate = input.sample_rate();

        let input = SameChannels {
            iter: input,
            channels: from_channels,
            sample_rate: from_sample_rate,
            until_check: 0,
            interval: 1,
            until_span_end: 0,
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
            if let Some(inner) = self.inner.as_mut() {
                if self.left_in_frame == 0 {
                    // `Speed` changes the sample rate at any time.
                    let converter = inner.inner_mut();
                    converter.set_input_rate(converter.inner().sample_rate);
                    self.left_in_frame = self.target_channels.get();
                }
                if let Some(value) = inner.next() {
                    self.left_in_frame -= 1;
                    return Some(value);
                }
                self.left_in_frame = 0;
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

/// Reads whole frames while the source keeps its number of channels.
///
/// This is also checked inside of a span, because not every source reports its spans, or reports
/// them correctly. The checks are not cheap, a player asks through ten sources inside each other.
#[derive(Clone, Debug)]
struct SameChannels<I> {
    iter: I,
    channels: ChannelCount,
    // The sample rate at the last check.
    sample_rate: SampleRate,
    // Samples until the next check, always whole frames.
    until_check: usize,
    // Frames from this check to the next one. The first ones are short, because `Speed` can get
    // its factor with the first sample.
    interval: usize,
    // Samples until the reported end of the span, 0 if it is unknown.
    until_span_end: usize,
    // The source goes on with another number of channels, and with the first one.
    changed: bool,
}

impl<I> SameChannels<I> {
    #[inline]
    pub fn inner_mut(&mut self) -> &mut I {
        &mut self.iter
    }
}

impl<I> SameChannels<I>
where
    I: Source,
{
    /// Whether the next frame still has the same number of channels.
    #[inline(never)]
    fn check(&mut self) -> bool {
        self.sample_rate = self.iter.sample_rate();
        self.changed = self.changed || self.iter.channels() != self.channels;
        if self.changed {
            return false;
        }

        let channels = self.channels.get() as usize;
        if self.until_span_end == 0 {
            // A span always ends between two frames here. Some sources report another end.
            let span_len = self.iter.current_span_len().unwrap_or(0);
            self.until_span_end = span_len.div_ceil(channels).saturating_mul(channels);
        }
        self.until_check = self.interval * channels;
        if self.until_span_end > 0 {
            self.until_check = self.until_check.min(self.until_span_end);
            self.until_span_end -= self.until_check;
        }
        self.interval = (2 * self.interval).min(FRAMES_BETWEEN_CHECKS);
        true
    }
}

impl<I> Iterator for SameChannels<I>
where
    I: Source,
{
    type Item = <I as Iterator>::Item;

    #[inline]
    fn next(&mut self) -> Option<<I as Iterator>::Item> {
        if self.until_check == 0 && !self.check() {
            return None;
        }
        self.until_check -= 1;
        self.iter.next()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

#[cfg(test)]
mod tests {
    use super::{UniformSourceIterator, FRAMES_BETWEEN_CHECKS};
    use crate::buffer::SamplesBuffer;
    use crate::math::nz;
    use crate::queue::queue;
    use crate::{ChannelCount, Sample, SampleRate, Source};
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    use std::sync::Arc;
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

    /// Each sample is its own number, so that the output shows the place in the source.
    struct Ramp {
        next: u32,
        sample_rate: Arc<AtomicU32>,
    }

    impl Iterator for Ramp {
        type Item = Sample;

        fn next(&mut self) -> Option<Sample> {
            self.next += 1;
            Some((self.next - 1) as Sample)
        }
    }

    impl Source for Ramp {
        fn current_span_len(&self) -> Option<usize> {
            None
        }

        fn channels(&self) -> ChannelCount {
            nz!(1)
        }

        fn sample_rate(&self) -> SampleRate {
            SampleRate::new(self.sample_rate.load(Relaxed)).unwrap()
        }

        fn total_duration(&self) -> Option<Duration> {
            None
        }
    }

    #[test]
    fn sound_goes_on_smoothly_when_its_rate_changes() {
        for target in [nz!(48000), nz!(44100)] {
            let sample_rate = Arc::new(AtomicU32::new(48000));
            let ramp = Ramp {
                next: 0,
                sample_rate: sample_rate.clone(),
            };
            let mut output = UniformSourceIterator::new(ramp, nz!(1), target);
            let mut last = output.next().unwrap();
            assert_eq!(last, 0.0);
            let mut ratio = 48000.0 / target.get() as Sample;
            for rate in [
                48000, 48001, 60000, 96000, 95999, 24000, 48000, 1, 44100, 200_000, 48000,
            ] {
                sample_rate.store(rate, Relaxed);
                let changed_at = last;
                let before = ratio;
                ratio = rate as Sample / target.get() as Sample;
                let mut steps_after = 0;
                while steps_after < 100 {
                    let place = output.next().unwrap();
                    let step = place - last;
                    // Every step has the old length until the next check, and then the new one.
                    if steps_after > 0 || (step - ratio).abs() < 0.001 {
                        steps_after += 1;
                    }
                    let expected = if steps_after > 0 { ratio } else { before };
                    assert!(
                        (step - expected).abs() < 0.001,
                        "step {step} instead of {expected} at {place} after {rate} Hz"
                    );
                    let latest = changed_at + (FRAMES_BETWEEN_CHECKS + 2) as Sample + before;
                    assert!(steps_after > 0 || place < latest, "still not {rate} Hz");
                    last = place;
                }
            }

            // With equal rates, the samples of the source come out unchanged again.
            sample_rate.store(target.get(), Relaxed);
            let unchanged: Vec<_> = output.skip(2048).take(100).collect();
            assert!(unchanged.iter().all(|place| place.fract() == 0.0));
            assert!(unchanged.windows(2).all(|place| place[1] - place[0] == 1.0));
        }
    }
}

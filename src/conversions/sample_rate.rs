use crate::common::{ChannelCount, SampleRate};
use crate::{math, Sample};
use std::collections::VecDeque;
use std::mem;

/// Iterator that converts from a certain sample rate to another.
#[derive(Clone, Debug)]
pub struct SampleRateConverter<I>
where
    I: Iterator,
{
    /// The iterator that gives us samples.
    input: I,
    /// The sample rate of the input.
    from: u32,
    /// The sample rate of the output.
    to: u32,
    /// Number of channels in the stream
    channels: ChannelCount,
    /// Whether `current_frame` and `next_frame` are in use. Samples pass through without them
    /// as long as both rates are equal.
    interpolating: bool,
    /// The place of the next output frame after `current_frame`, in units of `1 / to` of the
    /// distance between two input frames. The input rate does not change what a unit is.
    place: u64,
    /// The input frame before the next output frame, with one sample per channel.
    current_frame: Vec<I::Item>,
    /// The input frame right after `current_frame`. Empty at the end of the input.
    next_frame: Vec<I::Item>,
    /// The buffer containing the samples waiting to be output.
    output_buffer: VecDeque<I::Item>,
}

impl<I> SampleRateConverter<I>
where
    I: Iterator,
{
    /// Create new sample rate converter.
    ///
    /// The converter uses simple linear interpolation for up-sampling
    /// and discards samples for down-sampling. This may introduce audible
    /// distortions in some cases (see [#584](https://github.com/RustAudio/rodio/issues/584)).
    #[inline]
    pub fn new(
        input: I,
        from: SampleRate,
        to: SampleRate,
        num_channels: ChannelCount,
    ) -> SampleRateConverter<I> {
        let channels = num_channels.get() as usize;
        SampleRateConverter {
            input,
            from: from.get(),
            to: to.get(),
            channels: num_channels,
            interpolating: false,
            place: 0,
            current_frame: Vec::with_capacity(channels),
            next_frame: Vec::with_capacity(channels),
            output_buffer: VecDeque::with_capacity(channels),
        }
    }

    /// Changes the sample rate of the input. The sound goes on from the place where it is.
    ///
    /// Only call this between two output frames.
    #[inline]
    pub(crate) fn set_input_rate(&mut self, from: SampleRate) {
        self.from = from.get();
    }

    /// Destroys this iterator and returns the underlying iterator.
    #[inline]
    pub fn into_inner(self) -> I {
        self.input
    }

    /// Get mutable access to the iterator
    #[inline]
    pub fn inner_mut(&mut self) -> &mut I {
        &mut self.input
    }

    /// Get a reference to the underlying iterator
    #[inline]
    pub fn inner(&self) -> &I {
        &self.input
    }

    fn next_input_frame(&mut self) {
        mem::swap(&mut self.current_frame, &mut self.next_frame);
        self.next_frame.clear();
        let channels = self.channels.get() as usize;
        self.next_frame.extend(self.input.by_ref().take(channels));
    }
}

impl<I> Iterator for SampleRateConverter<I>
where
    I: Iterator<Item = Sample>,
{
    type Item = I::Item;

    fn next(&mut self) -> Option<I::Item> {
        // Short circuit if there are some samples waiting.
        if let Some(sample) = self.output_buffer.pop_front() {
            return Some(sample);
        }

        if !self.interpolating {
            if self.from == self.to {
                return self.input.next();
            }
            self.interpolating = true;
            self.place = 0;
            self.next_input_frame();
            self.next_input_frame();
        }

        let to = u64::from(self.to);
        while self.place >= to && !self.current_frame.is_empty() {
            self.place -= to;
            self.next_input_frame();
        }

        if self.next_frame.is_empty() {
            // The last frame has no other one after it, and is played once.
            self.output_buffer.extend(self.current_frame.drain(..));
        } else {
            let place = self.place as u32;
            for (current, next) in self.current_frame.iter().zip(&self.next_frame) {
                let sample = math::lerp(*current, *next, place, self.to);
                self.output_buffer.push_back(sample);
            }
        }
        self.place += u64::from(self.from);
        if self.from == self.to {
            // An earlier rate can leave the output between two input frames, which dampens high
            // tones. Go back to whole frames, so slowly that it cannot be heard.
            self.place -= (self.place % to).min(to.div_ceil(2048));
        }

        let first = self.output_buffer.pop_front();
        if first.is_none() {
            // The input is over. If it goes on later, it starts again.
            self.interpolating = false;
        }
        first
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let channels = usize::from(self.channels.get());
        let held = [&self.current_frame, &self.next_frame];
        let held = held.iter().filter(|frame| !frame.is_empty()).count();
        let apply = |samples: usize| {
            let frames = (samples / channels + held) as u128;
            let (from, to) = (u128::from(self.from), u128::from(self.to));
            let place = u128::from(self.place);
            // Output frames before the last input frame, and one for the last input frame unless
            // the steps are so large that they jump over it.
            let last = frames.saturating_sub(1) * to;
            let before = last.saturating_sub(place).div_ceil(from);
            let at_last = u128::from(place + before * from < frames * to);
            let output = (before + at_last) * channels as u128 + self.output_buffer.len() as u128;
            usize::try_from(output).unwrap_or(usize::MAX)
        };

        let (min, max) = self.input.size_hint();
        if self.interpolating || self.from != self.to {
            (apply(min), max.map(apply))
        } else {
            (min, max)
        }
    }
}

impl<I> ExactSizeIterator for SampleRateConverter<I> where I: ExactSizeIterator<Item = Sample> {}

#[cfg(test)]
mod test {
    use super::SampleRateConverter;
    use crate::common::{ChannelCount, SampleRate};
    use crate::math::nz;
    use crate::Sample;
    use core::time::Duration;
    use quickcheck::{quickcheck, TestResult};

    quickcheck! {
        /// Check that resampling an empty input produces no output.
        fn empty(from: SampleRate, to: SampleRate, channels: ChannelCount) -> TestResult {
            if from.get() > 384_000*2 || to.get() > 384_000*2 || channels.get() > 128
            {
                return TestResult::discard();
            }

            let input: Vec<Sample> = Vec::new();
            let output =
                SampleRateConverter::new(input.into_iter(), from, to, channels)
                  .collect::<Vec<_>>();

            assert_eq!(output, []);
            TestResult::passed()
        }

        /// Check that resampling to the same rate does not change the signal.
        fn identity(from: SampleRate, channels: ChannelCount, input: Vec<i16>) -> TestResult {
            if channels.get() > 128 { return TestResult::discard(); }
            let input = Vec::from_iter(input.iter().map(|x| *x as Sample));

            let output =
                SampleRateConverter::new(input.clone().into_iter(), from, from, channels)
                  .collect::<Vec<_>>();

            TestResult::from_bool(input == output)
        }

        /// Check that dividing the sample rate by k (integer) is the same as
        ///   dropping a sample from each channel.
        fn divide_sample_rate(to: SampleRate, k: u16, input: Vec<i16>, channels: ChannelCount) -> TestResult {
            if k == 0 || channels.get() > 128 || to.get() > 48000 {
                return TestResult::discard();
            }
            let input = Vec::from_iter(input.iter().map(|x| *x as Sample));

            let to = to as SampleRate;
            let from = to.get() * k as u32;

            // Truncate the input, so it contains an integer number of spans.
            let input = {
                let ns = channels.get() as usize;
                let mut i = input;
                i.truncate(ns * (i.len() / ns));
                i
            };

            let output =
                SampleRateConverter::new(input.clone().into_iter(), SampleRate::new(from).expect("to is nonzero and k is nonzero"), to, channels)
                  .collect::<Vec<_>>();

            TestResult::from_bool(input.chunks_exact(channels.get().into())
                         .step_by(k as usize).collect::<Vec<_>>().concat() == output)
        }

        /// Check that, after multiplying the sample rate by k, every k-th
        /// sample in the output matches exactly with the input.
        fn multiply_sample_rate(from: SampleRate, k: u8, input: Vec<i16>, channels: ChannelCount) -> TestResult {
            if k == 0 || from.get() > u16::MAX as u32 || channels.get() > 128 {
                return TestResult::discard();
            }
            let input = Vec::from_iter(input.iter().map(|x| *x as Sample));

            let from = from as SampleRate;
            let to = from.get() * k as u32;

            // Truncate the input, so it contains an integer number of spans.
            let input = {
                let ns = channels.get() as usize;
                let mut i = input;
                i.truncate(ns * (i.len() / ns));
                i
            };

            let output =
                SampleRateConverter::new(input.clone().into_iter(), from, SampleRate::new(to).unwrap(), channels)
                  .collect::<Vec<_>>();

            TestResult::from_bool(input ==
                       output.chunks_exact(channels.get().into())
                         .step_by(k as usize).collect::<Vec<_>>().concat())
        }

        #[ignore]
        /// Check that resampling does not change the audio duration,
        ///  except by a negligible amount (± 1ms). Reproduces #316.
        /// Ignored, pending a bug fix.
        fn preserve_durations(d: Duration, freq: f32, to: SampleRate) -> TestResult {
            use crate::source::{SineWave, Source};

            let source = SineWave::new(freq).take_duration(d);
            let from = source.sample_rate();

            let resampled =
                SampleRateConverter::new(source, from, to, nz!(1));
            let duration =
                Duration::from_secs_f32(resampled.count() as f32 / to.get() as f32);

            let delta = duration.abs_diff(d);
            TestResult::from_bool(delta < Duration::from_millis(1))
        }
    }

    #[test]
    fn upsample() {
        let input = vec![2.0, 16.0, 4.0, 18.0, 6.0, 20.0, 8.0, 22.0];
        let output = SampleRateConverter::new(input.into_iter(), nz!(2000), nz!(3000), nz!(2));
        assert_eq!(output.len(), 12); // Test the source's Iterator::size_hint()

        let output = output.map(|x| x.trunc()).collect::<Vec<_>>();
        assert_eq!(
            output,
            [2.0, 16.0, 3.0, 17.0, 4.0, 18.0, 6.0, 20.0, 7.0, 21.0, 8.0, 22.0]
        );
    }

    #[test]
    fn upsample2() {
        let input = vec![1.0, 14.0];
        let output = SampleRateConverter::new(input.into_iter(), nz!(1000), nz!(7000), nz!(1));
        let size_estimation = output.len();
        let output = output.map(|x| x.trunc()).collect::<Vec<_>>();
        assert_eq!(output, [1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0]);
        assert!((size_estimation as f32 / output.len() as f32).abs() < 2.0);
    }

    #[test]
    fn downsample() {
        let input = Vec::from_iter((0..17).map(|x| x as Sample));
        let output = SampleRateConverter::new(input.into_iter(), nz!(12000), nz!(2400), nz!(1));
        let size_estimation = output.len();
        let output = output.collect::<Vec<_>>();
        assert_eq!(output, [0.0, 5.0, 10.0, 15.0]);
        assert!((size_estimation as f32 / output.len() as f32).abs() < 2.0);
    }

    /// Every output sample is on the line between the two input samples around its place.
    #[test]
    fn follows_the_definition_for_any_two_rates() {
        let rates = [
            (8000, 48000),
            (44100, 48000),
            (48000, 44100),
            (96000, 48000),
            // The products of these do not fit into 32 bits.
            (96001, 48000),
            (47999, 96000),
            (191_999, 192_000),
        ];
        for (from, to) in rates {
            for frames in [1, 2, 3, 100, 3 * from as usize] {
                let input: Vec<Sample> = (0..2 * frames).map(|i| (i * i % 101) as Sample).collect();
                let (from_rate, to_rate) = (from.try_into().unwrap(), to.try_into().unwrap());
                let converter =
                    SampleRateConverter::new(input.clone().into_iter(), from_rate, to_rate, nz!(2));
                let expected_len = converter.len();
                let output: Vec<Sample> = converter.collect();
                assert_eq!(
                    output.len(),
                    expected_len,
                    "{frames} frames, {from} to {to} Hz"
                );
                for (index, frame) in output.chunks(2).enumerate() {
                    let place = index as u64 * from as u64;
                    let first = (place / to as u64) as usize;
                    let part = (place % to as u64) as f64 / to as f64;
                    for channel in 0..2 {
                        let sample = |frame: usize| input.get(2 * frame + channel).copied();
                        let left = sample(first).unwrap() as f64;
                        // The last frame has no neighbor and is played once.
                        let right = sample(first + 1).map_or(left, |x| x as f64);
                        let expected = left + (right - left) * part;
                        assert!((frame[channel] as f64 - expected).abs() < 0.001);
                    }
                }
            }
        }
    }
}

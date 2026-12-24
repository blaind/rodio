use std::time::Duration;

use super::SeekError;
use crate::common::{ChannelCount, SampleRate};
use crate::source::ChannelVolume;
use crate::{Float, Source};

/// A simple spatial audio source. The underlying source is transformed to Mono
/// and then played in stereo. The left and right channel's volume are amplified
/// differently depending on the distance of the left and right ear to the source.
#[derive(Clone)]
pub struct Spatial<I>
where
    I: Source,
{
    input: ChannelVolume<I>,
}

fn dist_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f32>()
}

impl<I> Spatial<I>
where
    I: Source,
{
    /// Builds a new `SpatialPlayer`, beginning playback on a stream.
    pub fn new(
        input: I,
        emitter_position: [f32; 3],
        left_ear: [f32; 3],
        right_ear: [f32; 3],
    ) -> Spatial<I>
    where
        I: Source,
    {
        let mut ret = Spatial {
            input: ChannelVolume::new(input, vec![0.0, 0.0]),
        };
        ret.set_positions(emitter_position, left_ear, right_ear);
        ret
    }

    /// Sets the position of the emitter and ears in the 3D world.
    pub fn set_positions(
        &mut self,
        emitter_pos: [f32; 3],
        left_ear: [f32; 3],
        right_ear: [f32; 3],
    ) {
        debug_assert!(left_ear != right_ear);
        let left_dist_sq = dist_sq(left_ear, emitter_pos);
        let right_dist_sq = dist_sq(right_ear, emitter_pos);
        let max_diff = dist_sq(left_ear, right_ear).sqrt();
        let left_dist = left_dist_sq.sqrt();
        let right_dist = right_dist_sq.sqrt();
        let left_diff_modifier = (((right_dist - left_dist) / max_diff + 1.0) / 4.0 + 0.5).min(1.0);
        let right_diff_modifier =
            (((left_dist - right_dist) / max_diff + 1.0) / 4.0 + 0.5).min(1.0);
        let left_dist_modifier = (1.0 / left_dist_sq).min(1.0);
        let right_dist_modifier = (1.0 / right_dist_sq).min(1.0);
        self.input
            .set_volume(0, (left_diff_modifier * left_dist_modifier) as Float);
        self.input
            .set_volume(1, (right_diff_modifier * right_dist_modifier) as Float);
    }
}

impl<I> Iterator for Spatial<I>
where
    I: Source,
{
    type Item = I::Item;

    #[inline]
    fn next(&mut self) -> Option<I::Item> {
        self.input.next()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.input.size_hint()
    }
}

impl<I> ExactSizeIterator for Spatial<I> where I: Source + ExactSizeIterator {}

impl<I> Source for Spatial<I>
where
    I: Source,
{
    #[inline]
    fn current_span_len(&self) -> Option<usize> {
        self.input.current_span_len()
    }

    #[inline]
    fn channels(&self) -> ChannelCount {
        self.input.channels()
    }

    #[inline]
    fn sample_rate(&self) -> SampleRate {
        self.input.sample_rate()
    }

    #[inline]
    fn total_duration(&self) -> Option<Duration> {
        self.input.total_duration()
    }

    #[inline]
    fn try_seek(&mut self, pos: Duration) -> Result<(), SeekError> {
        self.input.try_seek(pos)
    }
}

#[cfg(test)]
mod tests {
    use super::Spatial;
    use crate::buffer::SamplesBuffer;
    use crate::math::nz;
    use crate::queue::queue;
    use crate::source::UniformSourceIterator;
    use crate::Sample;

    /// The levels of the left and the right ear for an emitter on the axis through both ears.
    fn levels(emitter: f32, ear_gap: f32) -> (Sample, Sample) {
        let mut spatial = Spatial::new(
            SamplesBuffer::new(nz!(1), nz!(48000), vec![1.0; 4]),
            [emitter, 0.0, 0.0],
            [-ear_gap / 2.0, 0.0, 0.0],
            [ear_gap / 2.0, 0.0, 0.0],
        );
        (spatial.next().unwrap(), spatial.next().unwrap())
    }

    #[test]
    fn equidistant_emitter_has_equal_volume() {
        for ear_gap in [0.2, 2.0, 2.4] {
            let (left, right) = levels(0.0, ear_gap);
            assert_eq!(left, right);
        }
    }

    #[test]
    fn nearer_ear_is_louder() {
        for ear_gap in [0.2, 2.0, 2.4] {
            for distance in [0.5, 2.0, 5.3, 10.0, 100.0] {
                let (left, right) = levels(distance, ear_gap);
                assert!(right > left, "{distance} away, ears {ear_gap} apart");
                assert_eq!(levels(-distance, ear_gap), (right, left));
            }
        }
    }

    #[test]
    fn mono_clip_of_any_length_keeps_its_side() {
        let ears = ([-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]);
        for (from, to) in [(8000, 48000), (44100, 48000), (48000, 44100)] {
            let (from, to) = (from.try_into().unwrap(), to.try_into().unwrap());
            for length in (1..=65).chain([32_767, 32_768, 32_769]) {
                let clip = SamplesBuffer::new(nz!(1), from, vec![1.0; length]);
                let (input, queue) = queue(false);
                input.append(Spatial::new(clip, [5.0, 0.0, 0.0], ears.0, ears.1));
                let output: Vec<_> = UniformSourceIterator::new(queue, nz!(2), to).collect();
                assert_eq!(output.len() % 2, 0);
                let wrong = output.chunks(2).filter(|frame| frame[1] <= frame[0]);
                assert_eq!(wrong.count(), 0, "{length} samples, {from} to {to} Hz");
            }
        }
    }
}

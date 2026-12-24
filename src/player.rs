use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[cfg(feature = "crossbeam-channel")]
use crossbeam_channel::{Receiver, Sender};
use dasp_sample::FromSample;
#[cfg(not(feature = "crossbeam-channel"))]
use std::sync::mpsc::{Receiver, Sender};

use crate::mixer::Mixer;
use crate::source::SeekError;
use crate::Float;
use crate::{queue, source::Done, Source};

/// Handle to a device that outputs sounds.
///
/// Dropping the `Player` stops all its sounds. You can use `detach` if you want the sounds to continue
/// playing.
pub struct Player {
    queue_tx: Arc<queue::SourcesQueueInput>,
    sleep_until_end: Mutex<Option<Receiver<()>>>,

    controls: Arc<Controls>,
    sound_count: Arc<AtomicUsize>,

    detached: bool,
}

struct SeekOrder {
    pos: Duration,
    feedback: Sender<Result<(), SeekError>>,
}

impl SeekOrder {
    fn new(pos: Duration) -> (Self, Receiver<Result<(), SeekError>>) {
        #[cfg(not(feature = "crossbeam-channel"))]
        let (tx, rx) = {
            use std::sync::mpsc;
            mpsc::channel()
        };

        #[cfg(feature = "crossbeam-channel")]
        let (tx, rx) = {
            use crossbeam_channel::bounded;
            bounded(1)
        };
        (Self { pos, feedback: tx }, rx)
    }

    fn attempt<S>(self, maybe_seekable: &mut S)
    where
        S: Source,
    {
        let res = maybe_seekable.try_seek(self.pos);
        let _ignore_receiver_dropped = self.feedback.send(res);
    }
}

struct Controls {
    pause: AtomicBool,
    volume: Mutex<Float>,
    stopped: AtomicBool,
    speed: Mutex<f32>,
    to_clear: Mutex<u32>,
    seek: Mutex<Option<SeekOrder>>,
    position: Mutex<Duration>,
}

impl Player {
    /// Builds a new `Player`, beginning playback on a stream.
    #[inline]
    pub fn connect_new(mixer: &Mixer) -> Player {
        let (sink, source) = Player::new();
        mixer.add(source);
        sink
    }

    /// Builds a new `Player`.
    #[inline]
    pub fn new() -> (Player, queue::SourcesQueueOutput) {
        let (queue_tx, queue_rx) = queue::queue(true);

        let sink = Player {
            queue_tx,
            sleep_until_end: Mutex::new(None),
            controls: Arc::new(Controls {
                pause: AtomicBool::new(false),
                volume: Mutex::new(1.0),
                stopped: AtomicBool::new(false),
                speed: Mutex::new(1.0),
                to_clear: Mutex::new(0),
                seek: Mutex::new(None),
                position: Mutex::new(Duration::ZERO),
            }),
            sound_count: Arc::new(AtomicUsize::new(0)),
            detached: false,
        };
        (sink, queue_rx)
    }

    /// Appends a sound to the queue of sounds to play.
    #[inline]
    pub fn append<S>(&self, source: S)
    where
        S: Source + Send + 'static,
        f32: FromSample<S::Item>,
    {
        // Wait for the queue to flush then resume stopped playback
        if self.controls.stopped.load(Ordering::SeqCst) {
            if self.sound_count.load(Ordering::SeqCst) > 0 {
                self.sleep_until_end();
            }
            self.controls.stopped.store(false, Ordering::SeqCst);
        }

        let controls = self.controls.clone();

        let start_played = AtomicBool::new(false);

        let source = source
            .speed(1.0)
            // Must be placed before pausable but after speed & delay
            .track_position()
            .pausable(false)
            .amplify(1.0)
            .skippable()
            .stoppable()
            // If you change the duration update the docs for try_seek!
            .periodic_access(Duration::from_millis(5), move |src| {
                if controls.stopped.load(Ordering::SeqCst) {
                    src.stop();
                    *controls.position.lock().unwrap() = Duration::ZERO;
                }
                {
                    let mut to_clear = controls.to_clear.lock().unwrap();
                    if *to_clear > 0 {
                        src.inner_mut().skip();
                        *to_clear -= 1;
                        *controls.position.lock().unwrap() = Duration::ZERO;
                    } else {
                        *controls.position.lock().unwrap() =
                            src.inner().inner().inner().inner().get_pos();
                    }
                }
                let amp = src.inner_mut().inner_mut();
                amp.set_factor(*controls.volume.lock().unwrap());
                amp.inner_mut()
                    .set_paused(controls.pause.load(Ordering::SeqCst));
                amp.inner_mut()
                    .inner_mut()
                    .inner_mut()
                    .set_factor(*controls.speed.lock().unwrap());
                if let Some(seek) = controls.seek.lock().unwrap().take() {
                    seek.attempt(amp)
                }
                start_played.store(true, Ordering::SeqCst);
            });
        self.sound_count.fetch_add(1, Ordering::Relaxed);
        let source = Done::new(source, self.sound_count.clone());
        *self.sleep_until_end.lock().unwrap() = Some(self.queue_tx.append_with_signal(source));
    }

    /// Gets the volume of the sound.
    ///
    /// The value `1.0` is the "normal" volume (unfiltered input). Any value other than 1.0 will
    /// multiply each sample by this value.
    #[inline]
    pub fn volume(&self) -> Float {
        *self.controls.volume.lock().unwrap()
    }

    /// Changes the volume of the sound.
    ///
    /// The value `1.0` is the "normal" volume (unfiltered input). Any value other than `1.0` will
    /// multiply each sample by this value.
    #[inline]
    pub fn set_volume(&self, value: Float) {
        *self.controls.volume.lock().unwrap() = value;
    }

    /// Gets the speed of the sound.
    ///
    /// See [`Player::set_speed`] for details on what *speed* means.
    #[inline]
    pub fn speed(&self) -> f32 {
        *self.controls.speed.lock().unwrap()
    }

    /// Changes the play speed of the sound. Does not adjust the samples, only the playback speed.
    ///
    /// # Note:
    /// 1. **Increasing the speed will increase the pitch by the same factor**
    /// - If you set the speed to 0.5 this will halve the frequency of the sound
    ///   lowering its pitch.
    /// - If you set the speed to 2 the frequency will double raising the
    ///   pitch of the sound.
    /// 2. **Change in the speed affect the total duration inversely**
    /// - If you set the speed to 0.5, the total duration will be twice as long.
    /// - If you set the speed to 2 the total duration will be halve of what it
    ///   was.
    ///
    #[inline]
    pub fn set_speed(&self, value: f32) {
        *self.controls.speed.lock().unwrap() = value;
    }

    /// Resumes playback of a paused player.
    ///
    /// No effect if not paused.
    #[inline]
    pub fn play(&self) {
        self.controls.pause.store(false, Ordering::SeqCst);
    }

    // There is no `can_seek()` method as it is impossible to use correctly. Between
    // checking if a source supports seeking and actually seeking the sink can
    // switch to a new source.

    /// Attempts to seek to a given position in the current source.
    ///
    /// This blocks between 0 and ~5 milliseconds.
    ///
    /// As long as the duration of the source is known, seek is guaranteed to saturate
    /// at the end of the source. For example given a source that reports a total duration
    /// of 42 seconds calling `try_seek()` with 60 seconds as argument will seek to
    /// 42 seconds.
    ///
    /// # Errors
    /// This function will return [`SeekError::NotSupported`] if one of the underlying
    /// sources does not support seeking.
    ///
    /// It will return an error if an implementation ran
    /// into one during the seek.
    ///
    /// When seeking beyond the end of a source this
    /// function might return an error if the duration of the source is not known.
    pub fn try_seek(&self, pos: Duration) -> Result<(), SeekError> {
        let (order, feedback) = SeekOrder::new(pos);
        *self.controls.seek.lock().unwrap() = Some(order);

        if self.sound_count.load(Ordering::Acquire) == 0 {
            // No sound is playing, seek will not be performed
            return Ok(());
        }

        match feedback.recv() {
            Ok(seek_res) => {
                *self.controls.position.lock().unwrap() = pos;
                seek_res
            }
            // The feedback channel closed. Probably another SeekOrder was set
            // invalidating this one and closing the feedback channel
            // ... or the audio thread panicked.
            Err(_) => Ok(()),
        }
    }

    /// Pauses playback of this player.
    ///
    /// No effect if already paused.
    ///
    /// A paused sink can be resumed with `play()`.
    pub fn pause(&self) {
        self.controls.pause.store(true, Ordering::SeqCst);
    }

    /// Gets if a sink is paused
    ///
    /// Players can be paused and resumed using `pause()` and `play()`. This returns `true` if the
    /// sink is paused.
    pub fn is_paused(&self) -> bool {
        self.controls.pause.load(Ordering::SeqCst)
    }

    /// Removes all currently loaded `Source`s from the `Player`, and pauses it.
    ///
    /// See `pause()` for information about pausing a `Player`.
    pub fn clear(&self) {
        let len = self.sound_count.load(Ordering::SeqCst) as u32;
        *self.controls.to_clear.lock().unwrap() = len;
        self.sleep_until_end();
        self.pause();
    }

    /// Skips to the next `Source` in the `Player`
    ///
    /// If there are more `Source`s appended to the `Player` at the time,
    /// it will play the next one. Otherwise, the `Player` will finish as if
    /// it had finished playing a `Source` all the way through.
    pub fn skip_one(&self) {
        let len = self.sound_count.load(Ordering::SeqCst) as u32;
        let mut to_clear = self.controls.to_clear.lock().unwrap();
        if len > *to_clear {
            *to_clear += 1;
        }
    }

    /// Stops the sink by emptying the queue.
    #[inline]
    pub fn stop(&self) {
        self.controls.stopped.store(true, Ordering::SeqCst);
    }

    /// Destroys the sink without stopping the sounds that are still playing.
    #[inline]
    pub fn detach(mut self) {
        self.detached = true;
    }

    /// Sleeps the current thread until the sound ends.
    #[inline]
    pub fn sleep_until_end(&self) {
        if let Some(sleep_until_end) = self.sleep_until_end.lock().unwrap().take() {
            let _ = sleep_until_end.recv();
        }
    }

    /// Returns true if this sink has no more sounds to play.
    #[inline]
    pub fn empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the number of sounds currently in the queue.
    #[allow(clippy::len_without_is_empty)]
    #[inline]
    pub fn len(&self) -> usize {
        self.sound_count.load(Ordering::Relaxed)
    }

    /// Returns the position of the sound that's being played.
    ///
    /// This takes into account any speedup or delay applied.
    ///
    /// Example: if you apply a speedup of *2* to an mp3 decoder source and
    /// [`get_pos()`](Player::get_pos) returns *5s* then the position in the mp3
    /// recording is *10s* from its start.
    #[inline]
    pub fn get_pos(&self) -> Duration {
        *self.controls.position.lock().unwrap()
    }
}

impl Drop for Player {
    #[inline]
    fn drop(&mut self) {
        self.queue_tx.set_keep_alive_if_empty(false);

        if !self.detached {
            self.controls.stopped.store(true, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use crate::buffer::SamplesBuffer;
    use crate::math::nz;
    use crate::mixer::{mixer, MixerSource};
    use crate::source::SineWave;
    use crate::{ChannelCount, Player, Sample, SampleRate, Source};
    use std::time::Duration;

    const OUTPUT_RATES: [SampleRate; 2] = [nz!(48000), nz!(44100)];

    /// The frequency of a tone in the next half second of a mono output.
    fn frequency(output: &mut MixerSource) -> usize {
        let half_a_second = output.sample_rate().get() as usize / 2;
        let samples: Vec<_> = output.take(half_a_second).collect();
        let rising = samples.windows(2).filter(|x| x[0] <= 0.0 && x[1] > 0.0);
        2 * rising.count()
    }

    #[test]
    fn test_pause_and_stop() {
        let (player, mut source) = Player::new();

        assert_eq!(source.next(), Some(0.0));
        // TODO (review) How did this test passed before? I might have broken something but
        //      silence source should come first as next source is only polled while previous ends.
        //      Respective test in Queue seem to be ignored (see queue::test::no_delay_when_added()
        //      at src/queue.rs:293).
        let mut source = source.skip_while(|x| *x == 0.0);

        let v = vec![10.0, -10.0, 20.0, -20.0, 30.0, -30.0];

        // Low rate to ensure immediate control.
        player.append(SamplesBuffer::new(nz!(1), nz!(1), v.clone()));
        let mut reference_src = SamplesBuffer::new(nz!(1), nz!(1), v);

        assert_eq!(source.next(), reference_src.next());
        assert_eq!(source.next(), reference_src.next());

        player.pause();

        assert_eq!(source.next(), Some(0.0));

        player.play();

        assert_eq!(source.next(), reference_src.next());
        assert_eq!(source.next(), reference_src.next());

        player.stop();

        assert_eq!(source.next(), Some(0.0));

        assert!(player.empty());
    }

    #[test]
    fn test_stop_and_start() {
        let (player, mut queue_rx) = Player::new();

        let v = vec![10.0, -10.0, 20.0, -20.0, 30.0, -30.0];

        player.append(SamplesBuffer::new(nz!(1), nz!(1), v.clone()));
        let mut src = SamplesBuffer::new(nz!(1), nz!(1), v.clone());

        assert_eq!(queue_rx.next(), src.next());
        assert_eq!(queue_rx.next(), src.next());

        player.stop();

        assert!(player.controls.stopped.load(Ordering::SeqCst));
        assert_eq!(queue_rx.next(), Some(0.0));

        src = SamplesBuffer::new(nz!(1), nz!(1), v.clone());
        player.append(SamplesBuffer::new(nz!(1), nz!(1), v));

        assert!(!player.controls.stopped.load(Ordering::SeqCst));
        // Flush silence
        let mut queue_rx = queue_rx.skip_while(|v| *v == 0.0);

        assert_eq!(queue_rx.next(), src.next());
        assert_eq!(queue_rx.next(), src.next());
    }

    #[test]
    fn test_volume() {
        let (player, mut queue_rx) = Player::new();

        let v = vec![10.0, -10.0, 20.0, -20.0, 30.0, -30.0];

        // High rate to avoid immediate control.
        player.append(SamplesBuffer::new(nz!(2), nz!(44100), v.clone()));
        let src = SamplesBuffer::new(nz!(2), nz!(44100), v.clone());

        let mut src = src.amplify(0.5);
        player.set_volume(0.5);

        for _ in 0..v.len() {
            assert_eq!(queue_rx.next(), src.next());
        }
    }

    #[test]
    fn speed_set_before_the_first_sample_is_used() {
        for rate in OUTPUT_RATES {
            for speed in [0.5, 1.0, 2.0] {
                let (input, mut output) = mixer(nz!(1), rate);
                let player = Player::connect_new(&input);
                player.append(SineWave::new(440.0));
                player.set_speed(speed);
                output.by_ref().take(3000).for_each(drop);
                let expected = (440.0 * speed) as usize;
                let measured = frequency(&mut output);
                assert!(
                    measured.abs_diff(expected) <= 4,
                    "{measured} Hz at speed {speed} on {rate} Hz"
                );
            }
        }
    }

    /// A source that never reports a span, like a decoded WAV file.
    struct Wav {
        samples: Box<dyn Iterator<Item = Sample> + Send>,
        channels: ChannelCount,
        rate: SampleRate,
    }

    /// Two channels with a level each, without an end.
    fn stereo_wav(rate: SampleRate, left: Sample, right: Sample) -> Wav {
        Wav {
            samples: Box::new([left, right].into_iter().cycle()),
            channels: nz!(2),
            rate,
        }
    }

    impl Iterator for Wav {
        type Item = Sample;

        fn next(&mut self) -> Option<Sample> {
            self.samples.next()
        }
    }

    impl Source for Wav {
        fn current_span_len(&self) -> Option<usize> {
            None
        }

        fn channels(&self) -> ChannelCount {
            self.channels
        }

        fn sample_rate(&self) -> SampleRate {
            self.rate
        }

        fn total_duration(&self) -> Option<Duration> {
            None
        }
    }

    /// The first `count` frames of a stereo output that are not silent.
    fn first_frames(output: MixerSource, count: usize) -> Vec<(Sample, Sample)> {
        let samples: Vec<_> = output.take(48000).collect();
        let frames = samples.chunks_exact(2).map(|frame| (frame[0], frame[1]));
        frames
            .skip_while(|frame| *frame == (0.0, 0.0))
            .take(count)
            .collect()
    }

    #[test]
    fn left_channel_stays_left_from_the_first_frame() {
        for rate in OUTPUT_RATES {
            // How much of the silence is played before the sound arrives. Zero is Bevy's usual case.
            for silence in [0, 2, 100, 1022, 1024, 1026, 5000] {
                let (input, mut output) = mixer(nz!(2), rate);
                let player = Player::connect_new(&input);
                output.by_ref().take(silence).for_each(drop);
                player.append(stereo_wav(nz!(48000), 0.5, 0.0));
                let frames = first_frames(output, 5000);
                assert_eq!(frames.len(), 5000);
                let leaks = frames.iter().filter(|frame| frame.1 != 0.0).count();
                assert_eq!(leaks, 0, "after {silence} samples on {rate} Hz");
                assert_eq!(frames[10].0, 0.5);
            }
        }
    }

    #[test]
    fn second_sound_starts_in_its_own_format() {
        for rate in OUTPUT_RATES {
            for length in [100, 101, 40_000, 40_001] {
                let buffer = SamplesBuffer::new(nz!(1), nz!(48000), vec![0.25; length]);
                let wav = Wav {
                    samples: Box::new(std::iter::repeat_n(0.25, length)),
                    channels: nz!(1),
                    rate: nz!(48000),
                };
                let sources: [Box<dyn Source + Send>; 2] = [Box::new(buffer), Box::new(wav)];
                for first in sources {
                    let (input, output) = mixer(nz!(2), rate);
                    let player = Player::connect_new(&input);
                    player.append(first);
                    player.append(stereo_wav(nz!(24000), 0.5, -0.5));
                    let samples: Vec<_> = output.take(100_000).collect();
                    let frames: Vec<_> = samples.chunks_exact(2).collect();
                    let begin = frames.iter().position(|frame| frame[1] < 0.0).unwrap();
                    // The queue waits until the mixer has asked for the new format.
                    assert!(begin.abs_diff(length * rate.get() as usize / 48000) < 40);
                    assert!(frames[begin + 4..]
                        .iter()
                        .all(|frame| **frame == [0.5, -0.5]));
                }
            }
        }
    }

    #[test]
    fn first_moment_has_the_right_frequency() {
        for rate in OUTPUT_RATES {
            for speed in [1.0, 2.0] {
                let tone: Vec<Sample> = SineWave::new(3000.0).take(48000).collect();
                // The same samples at a sixth of the rate are 500 Hz.
                let clip = SamplesBuffer::new(nz!(1), nz!(8000), tone);
                let (input, output) = mixer(nz!(2), rate);
                let player = Player::connect_new(&input);
                player.append(clip);
                player.set_speed(speed);
                // Exactly four waves, so that each wrong millisecond counts.
                let count = (rate.get() as f32 * 4.0 / (500.0 * speed)) as usize;
                let frames = first_frames(output, count);
                let rising = frames.windows(2).filter(|x| x[0].0 <= 0.0 && x[1].0 > 0.0);
                let rising = rising.count();
                assert!((3..=4).contains(&rising), "{rising} on {rate} Hz, {speed}");
            }
        }
    }

    #[test]
    fn speed_changes_a_sound_that_plays() {
        for rate in OUTPUT_RATES {
            let sine = || SineWave::new(440.0);
            let sources: [Box<dyn Source + Send>; 2] = [
                Box::new(sine()),
                Box::new(sine().take_duration(Duration::from_secs(20))),
            ];
            for source in sources {
                let (input, mut output) = mixer(nz!(1), rate);
                let player = Player::connect_new(&input);
                player.append(source);
                output.by_ref().take(7000).for_each(drop);
                for speed in [2.0, 0.5, 1.37, 1.0] {
                    player.set_speed(speed);
                    // The player looks for changes every 5 ms of the source.
                    output.by_ref().take(1000).for_each(drop);
                    let expected = (440.0 * speed) as usize;
                    let measured = frequency(&mut output);
                    assert!(
                        measured.abs_diff(expected) <= 4,
                        "{measured} Hz at speed {speed} on {rate} Hz"
                    );
                }
            }
        }
    }
}

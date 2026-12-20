# video-dubbing

Dubs a video into another language: speech recognition, translation by a local model, and voice-cloned speech, either for a whole file or live.

## Language

**Segment**:
One subtitle line to translate and dub: its time span, source text and target text. A file is dubbed **Segment** by **Segment**.
_Avoid_: line, sentence, cue

**Chunk**:
The 3–5 seconds of 16 kHz audio the live page sends at a time; one **Chunk** gives one live result.
_Avoid_: segment (in live mode), frame, buffer

**File mode**:
Dubbing a whole video file into a new audio track, with an editing step before rendering.
_Avoid_: batch mode, offline mode

**Live mode**:
Translating speech as it plays in the browser, one **Chunk** at a time, without voice output.
_Avoid_: live bar, streaming mode

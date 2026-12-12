# Using Jarvis

[← Back to the README](../README.md)

Asking questions at the prompt, asking about one file, follow-ups and clarifying
questions, the References list, and spoken answers.

## Asking questions

Start Jarvis with the folder of documents to answer from (see [Run](installation.md#run)),
then type a question at the `You:` prompt and press Enter. An empty line is ignored.

### Long or pasted text

A terminal hands Jarvis one line at a time, so text with line breaks needs one of these:

- **A block.** Type `<<<` on its own line, paste or type any number of lines (blank
  lines and paragraph breaks are fine), then type `>>>` on its own line, or press
  Ctrl-D. Everything between the markers is one question; the markers themselves are
  removed. Jarvis says so if nothing was captured.
- **A plain paste.** Pasting several lines straight at the prompt also arrives as one
  question: Jarvis collects the lines that came with the paste and says how many it
  joined. (This applies when you type into a terminal, not when input is piped in.)
- **Paste markers are removed.** Some terminals, macOS Terminal among them, wrap pasted
  text in invisible "bracketed paste" codes; Jarvis strips them, so they never end up
  in the question or hide the closing `>>>`.

However it arrives, one message is one question: Jarvis joins its lines with spaces
and drops control characters before searching and answering. Your question can
therefore come before, after or in the middle of the text you paste ("What does this
say about pricing? <pasted text>"), and the whole message is read as asked. A
follow-up message is still read together with the question it continues.

macOS passes a program at most about 1,024 characters of a **single** line and drops
the rest of it, including the Enter. Text with line breaks is unaffected, but one very
long line (for example a paragraph copied without breaks) is cut off. For such text,
use a file.

### A file as the question

Enter the path of a text file (starting with `/` or `~`, quoted or with escaped
spaces), or drag the file onto the prompt, which types its path. Jarvis reads the whole
file and says how many characters it read. Anything typed after the path is asked as
the question about that text:

```text
You: ~/Desktop/job_posting.txt Which of my resumes fits this best?
```

The file is read as plain text, so use a text file (`.txt`, `.md` and similar), not
a PDF or Word document. A path that does not name a readable file is treated as an
ordinary question.

### Cancelling and quitting

- **Ctrl-C** cancels what you are typing, or the answer being prepared, and returns to
  the prompt.
- **`exit`** or **`quit`**, or **Ctrl-D** at the prompt, ends the session. Jarvis stops
  any speech still waiting, closes the voice, and unloads the language model from
  Ollama (see `JARVIS_LLM_KEEP_ALIVE` in [Configuration](configuration.md)).

## Asking about one file, or about your files

- **Name a file** in the question ("What is in resume.pdf?", "Summarize the
  offer_letter.docx") and Jarvis answers from that file's full text, in page and
  section order, rather than from search results. File names ending in `.pdf`, `.doc`,
  `.docx`, `.xls`, `.xlsx`, `.csv`, `.txt`, `.png`, `.jpg` or `.jpeg` are recognised.
  If the file was read but none of its text was usable (for example a poor scan),
  Jarvis says so and names the setting that keeps noisier text; if no such file was
  indexed, it says that instead.
- **A named file in any other question** ("What is the start date in
  offer_letter.docx?") puts that file's passages first in the evidence.
- **An overview of your files**: asking for the details, facts or information in your
  documents or files gives a direct scan that lists up to eight files with a concrete
  detail from each.

## Follow-ups and clarifying questions

Jarvis understands follow-up questions by meaning (see
[How Jarvis works](architecture.md#conversation--output)). Two more things shape a
conversation:

- **"Which year?"** When a question asks for an amount that changes over time (a
  limit, rate, price, cost, "how much") without naming a year, the evidence found
  covers two or more years, and no complete answer could be given, Jarvis asks which
  year you mean instead of guessing, and lists the years it found (after a partial
  answer, the question follows it). Reply with the year and the original question is
  answered for it. Jarvis asks at most once in a row; if the reply still does not
  settle it, the evidence is shown instead.
- **Rejecting the evidence.** If you reply that the evidence was not relevant or did
  not answer the question ("that's irrelevant", "wrong evidence", "that doesn't answer
  it"), Jarvis searches again without carrying the previous evidence into that turn.

## The References list

The printed answer keeps every value, date and name, but its source citations are
moved out of the sentences into a **References** list underneath, each source once
(`file (page N)`; an email by subject, sender and date). A file name woven into a
sentence reads "the document". Files in the folder you started Jarvis with that
produced no usable text are listed there too, marked
"present but not indexed (no extractable data)", so you know they were not searched.

## Spoken answers

Every answer is also read aloud, unless speech is switched off (`JARVIS_ENABLE_TTS=0`).
The printed answer and the next prompt never wait for the voice. Citations are not
read aloud, and numbers, abbreviations and codes are read by their meaning (see
[How Jarvis works](architecture.md#conversation--output)).

- **Kokoro** is the default voice.
- **Chatterbox** speaks in a cloned voice (`JARVIS_TTS_ENGINE=chatterbox`, with the
  settings in [Configuration](configuration.md#text-to-speech)), using Chatterbox's
  original English model (`ChatterboxTTS`), not its multilingual models. It runs in its own
  process and makes the audio in pieces of a sentence or two; a long answer starts
  playing once the first pieces are ready, with about one short pause later on.
- **Fallback.** If Chatterbox is selected but not set up, Jarvis says so at startup and
  uses Kokoro. If Chatterbox fails before an answer is heard, Kokoro reads that answer;
  if it fails partway through, Jarvis prints a notice instead of starting the answer
  over, and restarts the voice for the next answer.

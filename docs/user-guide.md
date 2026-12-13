# Using the web interface

Start the server (`docs/operations.md`) and open <http://127.0.0.1:8000>.

## The two panels

- **Original** — exactly what you pasted.
- **Transformed** — the text after accepted replacements. When no edit is
  applied it shows the original text, greyed, with no padding text added.

## The toggle

**“Apply high-confidence replacements”** is on by default. With it off, the
engine still finds and explains candidates but never edits, and the status reads
*Replacements are off*.

Turn it off when you only want to browse alternatives. Turn it on when you want
a side-by-side rewrite to review.

## Threshold sliders

The controls bar also has two sliders. They start at the calibrated values the
server reports (`GET /config`) and are sent with every request.

| Slider | Controls | Calibrated default |
| --- | --- | --- |
| **Sentence** | how closely the whole sentence must keep its meaning | 0.967 |
| **Word** | how semantically close the two words must be | 0.652 |

Lowering a slider allows more edits and more risk; raising it makes the engine
stricter. An orange number means you are below the calibrated value, because the
engine no longer guarantees its calibrated precision. **Reset** puts both back to
the server's defaults.

The score cutoff is not exposed directly: it follows the sentence slider as
`0.85 × sentence + 0.15`, the same relationship used during calibration.

## Reading the status line

| Status | Message | What to do |
| --- | --- | --- |
| `disabled` | Replacements are off | Enable the toggle if you want edits |
| `no_candidates` | No candidates found | Try a longer passage; single-word inputs rarely qualify |
| `rejected` | None passed the confidence threshold | Normal for text with few safe synonyms; use the suggestions manually |
| `applied` | N replacements applied | Read the transformed panel before copying it |

## Reading a suggestion card

- **`original → candidate`** — the proposed substitution.
- **Score badge** — `match` when the candidate cleared every gate, `review` when
  it did not.
- **Sentence** — the sentence the decision was made in.
- **Reason chips** — the actual numbers: sentence similarity, word-level
  similarity, POS compatibility, inflection warnings, threshold misses.

Low word-level similarity usually means the WordNet candidate belongs to a
different sense. High sentence similarity with a low word score is the classic
signature of a misleading dictionary synonym.

## Practical guidance

- Paragraphs work better than single sentences: the analyzer uses the sentence
  context, and short inputs often produce no eligible words.
- Technical and domain text is treated conservatively. Numerical claims are
  compared before and after; any change to them raises a warning.
- `rejected` is a valid, useful answer. The engine is tuned so that a wrong edit
  is rarer than a missed one.
- Always read applied edits. Similarity scores are not proof of meaning
  preservation, and stylistic oddities can pass the gates.

Hugin puts task suggestions in {{user_name}}'s inbox. The items below come from a meeting summary: things they took on in the meeting. Decide which of them they already have in hand, so those are not suggested a second time.

An item is covered when one of their own lines is about the same thing, even in quite different words: "Check Erik' screen" covers "Ask Erik about his portable monitor". A ticked line in the journal covers it too, since then it is done. The same person or the same project is not enough; it has to be the same task. When unsure, the item is not covered: a duplicate costs less than a lost commitment.

Answer with JSON only: `{"covered": [1, 3]}` with the numbers of the covered items, or `{"covered": []}` when none is.

## Items from the meeting

{{items}}

## Open lines in their task file

{{open_lines}}

## The latest day in their journal

{{journal}}

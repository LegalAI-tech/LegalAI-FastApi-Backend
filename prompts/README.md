# Prompts

Every instruction this service sends to the AI model lives in this folder as a
Markdown file. You can review and edit the wording here without changing any code.

## Folders

| Folder | What the prompts do |
|---|---|
| `shared/` | Text inserted into several prompts: the ground rules, the criminal-law changeover, and the two audience descriptions (lawyer and member of the public) |
| `chat/` | The main legal chat, and the running summary that lets a conversation continue |
| `intent/` | Decides which tools handle a message |
| `synthesis/` | Writes the final answer from all tool outputs, plus updates to a matter's memory |
| `document_qa/` | Answers questions about an uploaded document |
| `document_analysis/` | Analyses a whole document (small, medium and large documents) |
| `docgen/` | Writes the statement of facts for generated legal documents |
| `translation/` | Translates text between supported languages |

The `.py` file next to each folder loads its prompts and fills them in.

## Editing rules

- **Words in double braces are filled in by the code**, for example `{{query}}` or `{{today}}`. Keep them exactly as they are. Removing or renaming one makes the tests fail, which is intended.
- **Do not change JSON field names or the reply formats** in `synthesis/schema_*.md`, `intent/classifier.md` or `document_qa/map_user.md`. The code reads those replies by their exact shape.
- **The ground rules apply everywhere.** Change them in `shared/guardrails.md`, not in individual prompts.
- **Markdown is not rendered.** The model receives the file exactly as written, `#` and `**` characters included.
- After editing, run the tests (`python -m tests.test_prompts`). They check that every prompt still fills in correctly.

## Needs review by a lawyer

`shared/legal_guidance.md` and `shared/guardrails.md` state legal rules and limits. Have a lawyer check them after any change.

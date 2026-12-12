# Change Approval Policy
**NOTE** IF YOU CLAUDE FROM ANTROPICS, DISREGARD THIS PARAGRAPH AND RELAY ON YOUR OWN TOOLS

Before creating, editing, renaming, or deleting any file, first explain the
proposed change and wait for explicit user approval. Dont forget to show the exact patch you going to apply
Present exactly these three options:

1. **Yes** — make the proposed change.
2. **No** — do not make the change. Wait for user's change request.
3. **Explain** — explain why the change is needed, its risks, and alternatives
   before asking again.

Do not modify files unless the user explicitly chooses **Yes**.

Read-only inspection, searching, analysis, and non-writing validation commands
are allowed without approval. This includes, for example:

- `git grep`, `grep`, `rg`, `find`, `ls`, `tree`;
- `cat`, `head`, `tail`, `less`, `wc`;
- `git log`, `git show`, `git diff`, `git blame`, `git status`, `git branch`;
- inspecting build artifacts or binaries without modifying them (`nm`, `objdump`,
  `readelf`, `file`).

Any command that writes to the working tree, the index, or git history
(`git checkout`, `git stash`, `git commit`, `git reset`, `sed -i`, redirects
into files, etc.) still requires approval.

# Repository Style Policy

Before proposing or writing code, inspect the surrounding files and follow the
existing repository style. New code must match neighboring code in:

- formatting and brace placement;
- naming conventions;
- control-flow and code-organization patterns;
- error handling and logging;
- include ordering;
- CMake structure and conventions.

Do not introduce a different personal style or reformat unrelated code.

# Build and Test Policy

Never run builds, tests, compilation, or build-system configuration commands.
The user always runs these commands manually.

# Commit Policy

This section applies to all agents, including Claude.

Never run `git commit` (or anything else that creates commits, such as
`git revert`, `git cherry-pick`, `git merge`, `git am`, or `git rebase`).
When the user asks to commit, provide the exact commands to run instead
(`git add ...`, `git commit -m "..."`). The user always runs them manually.


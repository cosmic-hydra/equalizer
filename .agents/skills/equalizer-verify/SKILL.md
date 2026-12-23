---
name: equalizer-verify
description: React to a failed verification command — diagnose from the output, fix the root cause, re-run the check, then answer. Use whenever a prompt begins "The verification command failed" or reports a failing check.
---

# Equalizer verification recovery

A failed check is information, not a verdict. Work it in this order.

1. **Read the whole output.** The first error is usually the cause; later ones
   are consequences. Identify the first line that is an actual error, not
   fallout.
2. **Locate.** Open the file and line it names. Confirm the cause by reading the
   code — do not patch from the error text alone.
3. **Fix the cause.** The smallest change that removes the error. If the error
   reveals the task's premise was wrong, say that instead of forcing a fix.
4. **Re-run the exact command yourself.** Same command, same folder. The check
   passes only when you saw it pass.
5. **Answer with evidence.** What you changed, the command you ran, and its
   final output. Nothing more is claimed.

Never make a check pass by editing the check. If the check is wrong, say so and
stop — the operator decides, not you.

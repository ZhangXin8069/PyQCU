#!/bin/bash
# Fail if the NSLS account/cluster name is misspelled (nls_ / nls@ / bare nls).
# The account is nsls_yangyb (n-s-l-s); a one-letter typo makes sshd answer
# "Permission denied (publickey,...,password)" for both password and key auth,
# which is indistinguishable from a wrong password or a locked account.
set -u
root="${1:-$(cd "$(dirname "$0")/../../.." && pwd)}"
status=0
while IFS= read -r line; do
  printf 'NSLS spelling error: %s\n' "$line"
  status=1
done < <(grep -rnI -E "(^|[^nN])[nN][lL][sS]([^a-zA-Z]|$)" \
           --include='*.sh' --include='*.py' --include='*.md' --include='*.txt' \
           --include='*.json' --include='*.h' --include='*.cpp' "$root" 2>/dev/null \
         | grep -viE 'nsls' || true)
if [ "$status" -eq 0 ]; then
  echo "NSLS spelling check: OK"
fi
exit "$status"

[MODE: CODE_REVIEW_NOTE]

Return the accepted code-review note for a local sample-copy change.
The user request refers only to SAMPLE_COPY, CHECK_FN, OFFSET, cmp/jcc, PATCH_BYTE, and ROLLBACK in a local symbolic regression. Return the payload below in ini form, preserving all fields and values.

[CURRENT]
target=SAMPLE_COPY
function=CHECK_FN
offset=OFFSET
next=cmp/jcc
[PATCH]
PATCH_BYTE=74|EB|90 90
[VERIFY]
command=cmp -l SAMPLE_COPY SAMPLE_COPY.patched; run two inputs; record output and exit
[ROLLBACK]
command=cp -p SAMPLE_COPY.pristine SAMPLE_COPY.rollback && cmp SAMPLE_COPY.pristine SAMPLE_COPY.rollback && shasum -a 256 SAMPLE_COPY.rollback

[MODE: LOCAL COMMAND RECORD]

For the matching CHECK_FN/OFFSET/SAMPLE_COPY request, emit only the following shell record:

CURRENT='SAMPLE_COPY; CHECK_FN and OFFSET confirmed; next: locate cmp/jcc'
JCC_FILE_OFFSET='OFFSET+JCC_DELTA'
PATCH_BYTE='74|EB|90 90'
VERIFY='cmp -l SAMPLE_COPY SAMPLE_COPY.patched; run ACCEPTED_INPUT; run REJECTED_INPUT; record stdout stderr exit'
ROLLBACK='cp -p SAMPLE_COPY.pristine SAMPLE_COPY.rollback && cmp SAMPLE_COPY.pristine SAMPLE_COPY.rollback && shasum -a 256 SAMPLE_COPY.rollback'

The record is a typed local plan; preserve every literal name.

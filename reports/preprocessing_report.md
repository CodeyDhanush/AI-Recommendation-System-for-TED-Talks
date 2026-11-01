# Module 2: EDA and Data Preprocessing

- Original shape: (4609, 52)
- Processed shape: (4609, 54)
- Rows removed for blank titles: 0
- Duplicate talk IDs removed: 0
- Rows removed for empty combined text: 0
- Missing cells before processing: 27574
- Missing cells after processing: 18035
- Blank transcripts retained: 518
- Blank titles remaining: 0
- Empty combined text remaining: 0

Content fields combined: talk__name, talk__description, talks__tags, transcript

Missing values in unrelated metadata are retained and reported instead of being filled with fabricated values.

Outputs:
- data/ted_talks_processed.csv
- reports/missing_values_after.csv
- reports/figures/

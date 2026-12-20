# PatrolIQ - Data Quality Report

Source: Chicago Data Portal, *Crimes - 2001 to Present* (ijzp-q8t2), the 600,000 most recent records (ORDER BY date DESC).

## Raw data profile

- Rows: **600,000**, columns: **22**
- Date range: 2024-06-18 05:00:00 -> 2026-12-11 00:00:00
- Duplicate ids: 0; fully duplicate rows: 0
- Coordinates outside the Chicago bounding box: 0
- Distinct crime types: 31, location descriptions: 135, districts: 24
- Records stamped exactly 00:00: 3.68% (date-only reports, e.g. fraud - this inflates the midnight hour and is called out in the EDA)

### Missing values (raw)

| column | missing | % |
|---|---:|---:|
| location_description | 2,859 | 0.476 |
| ward | 1 | 0.0 |
| community_area | 11 | 0.002 |
| x_coordinate | 3,940 | 0.657 |
| y_coordinate | 3,940 | 0.657 |
| latitude | 3,940 | 0.657 |
| longitude | 3,940 | 0.657 |
| location | 3,940 | 0.657 |

## Cleaning steps

| step | rows remaining |
|---|---:|
| start | 600,000 |
| after dedup | 600,000 |
| after bad dates | 600,000 |
| after missing coords | 596,060 |
| after bbox filter | 596,060 |
| after admin fill | 596,033 |
| final | 596,033 |

Actions: duplicate ids removed (latest `updated_on` kept); unparseable dates dropped; text upper-cased and trimmed; legacy crime-type spellings merged (e.g. CRIM SEXUAL ASSAULT -> CRIMINAL SEXUAL ASSAULT); missing location description -> UNKNOWN; rows without coordinates or outside the city dropped (they cannot be placed on a map); missing ward / community area / district filled with the most common value for the same police beat.

## Validation checks (all passed)

- [x] no duplicate ids
- [x] no missing coordinates
- [x] latitude inside Chicago
- [x] longitude inside Chicago
- [x] hour in 0-23
- [x] month in 1-12
- [x] district in 1-31
- [x] ward in 1-50
- [x] community area in 1-77
- [x] arrest is boolean
- [x] primary type never blank

## Clean data

- Rows: **596,033** (99.34% of raw retained)
- Date range: 2024-06-18 05:00:00 -> 2026-12-11 00:00:00
- Crime types after merging spellings: 31
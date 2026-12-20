# PatrolIQ - Exploratory Data Analysis

Dataset after cleaning: **596,033 crimes**, 18 Jun 2024 - 11 Dec 2026.

## Key insights

1. **31 crime types.** The top 5 (Theft, Battery, Criminal Damage, Assault, Motor Vehicle Theft) account for 68.7% of all crimes; THEFT alone is 23.0%.
2. **Time of day.** The 00:00-00:59 hour holds 6.8% of records, but 3.6% are stamped exactly 00:00 - reports with a date and no time. Ignoring that hour, crime peaks at 12:00 and is lowest at 5:00. The afternoon/evening block 12:00-20:59 holds 46.6% of crimes.
3. **Day of week.** Busiest day: Friday (88,012); quietest: Tuesday (83,165). Weekend share is 28.8% (2 of 7 days = 28.6%).
4. **Trend.** The sample covers 18 Jun 2024 to 11 Dec 2026 (906 full days), averaging 658 crimes/day (min 136, max 920).
5. **Seasonality** (normalised per day, because the sample does not cover every month equally): Summer is the busiest season (712/day) and Winter the quietest (583/day); peak month is July.
6. **Arrests.** Overall arrest rate is 15.4%. Highest: Concealed Carry License Violation (98%), Narcotics (96%) - offences discovered *by* police. Lowest: Deceptive Practice (2.8%).
7. **Domestic incidents** are 18.9% of crimes. Arrest rate is 16.0% for domestic vs 15.3% for non-domestic (phi correlation arrest-domestic = 0.007).
8. **Geography.** Crime is concentrated: the busiest 5% of ~1 km grid cells hold 20.5% of crimes. The busiest police district is 8 (38,437 crimes), the quietest 20 (12,582). Busiest community areas (CPD numbering): #25 (29,915), #8 (27,291), #28 (26,142).
9. **Where.** Street (26.9%), Apartment (19.4%) and Residence (11.8%) are the most common locations.
10. **Violent crime timing.** Between 22:00 and 02:59 (excluding the 00:00 date-only spike) 39.5% of crimes are violent, vs 33.0% over the whole day - late night is when violent crime makes up the largest share.
11. **Weekday vs weekend.** 01:00-04:59 holds 15.1% of weekend crimes vs 9.5% of weekday crimes - weekends shift crime into the early hours.

## Statistical summary

|                      |   count |     mean |      std |   min |    25% |      50% |      75% |       max |
|:---------------------|--------:|---------:|---------:|------:|-------:|---------:|---------:|----------:|
| hour                 |  596033 |   12.473 |    6.835 |  0    |   8    |   13     |   18     |    23     |
| month                |  596033 |    7.066 |    3.206 |  1    |   5    |    7     |   10     |    12     |
| crime_severity_score |  596033 |    4.966 |    1.655 |  1    |   4    |    4     |    7     |    10     |
| dist_downtown_km     |  596033 |   10.498 |    5.566 |  0.02 |   6.69 |   10.502 |   14.135 |    28.779 |
| cell_crime_count     |  596033 | 1834.08  | 1701.04  |  1    | 863    | 1429     | 2139     | 10004     |
| arrest               |  596033 |    0.154 |    0.361 |  0    |   0    |    0     |    0     |     1     |
| domestic             |  596033 |    0.189 |    0.391 |  0    |   0    |    0     |    0     |     1     |
| is_weekend           |  596033 |    0.288 |    0.453 |  0    |   0    |    0     |    1     |     1     |
| is_violent           |  596033 |    0.33  |    0.47  |  0    |   0    |    0     |    1     |     1     |

## Engineered feature groups

- **time**: hour, hour_sin, hour_cos, day_of_week_num, dow_sin, dow_cos, month, month_sin, month_cos, is_weekend, is_night
- **location**: latitude, longitude, dist_downtown_km, district, community_area, ward, cell_crime_log, district_cluster, location_group_code
- **crime type**: crime_severity_score, is_violent, primary_type_freq, domestic, arrest

## Figures

### Crime type distribution

![Crime type distribution](figures/01_crime_types.png)

### Hourly pattern

![Hourly pattern](figures/02_hourly.png)

### Day x hour heatmap

![Day x hour heatmap](figures/03_day_hour_heatmap.png)

### Daily trend

![Daily trend](figures/04_daily_trend.png)

### Monthly and seasonal pattern

![Monthly and seasonal pattern](figures/05_month_season.png)

### Arrest rate by type

![Arrest rate by type](figures/06_arrest_rate.png)

### Domestic incidents

![Domestic incidents](figures/07_domestic.png)

### Geographic density

![Geographic density](figures/08_geo_density.png)

### Crimes by district

![Crimes by district](figures/09_districts.png)

### Location types

![Location types](figures/10_locations.png)

### Violent crime timing

![Violent crime timing](figures/11_violent_hourly.png)

### Weekday vs weekend

![Weekday vs weekend](figures/12_weekday_weekend.png)

### Feature correlation

![Feature correlation](figures/13_feature_correlation.png)

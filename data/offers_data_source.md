# Offer sample provenance

The UTF-8 arrays were sampled on 2026-11-07 using random.Random(42).sample
over active sitemap URLs. Just Join IT supplied 300 of 11,161 entries.
RocketJobs supplied 297 from 15,045 URLs. Three sampled pages lacked JobPosting.

The original fetch_offers.py process followed active-jobs.xml to the sitemap
parts, sampled individual ad URLs, then extracted schema.org JobPosting JSON-LD.
It requested one page per second with the CVPilotAgent-student-project user
agent and up to four attempts. It avoided filtered listings and API endpoints.
The collection notes did not review site terms. New updates require written
consent. Historical samples do not demonstrate current job availability.

## Record schema

- id is the URL slug and is unique within source (justjoin or rocketjobs).
  url, title and company identify the original posting and employer.
- location stores only the first city. remote reflects TELECOMMUTE and can
  coexist with a city. There is no independent hybrid field.
- employment_type is a nullable list of contract codes.
- salary_min, salary_max, salary_currency and salary_unit may be null. Normalize
  currency and HOUR, DAY, MONTH or YEAR before comparing compensation.
  Only 102 Just Join IT and 77 RocketJobs records supplied ranges.
- date_posted and valid_through are ISO dates. Recent posting dates may
  reflect refreshes. Do not infer the original publication date from them.
- description is plain text converted from HTML paragraphs and list items.
  Requirements and seniority must be inferred from descriptions or titles.

Source text mixes English and Polish. City spellings vary and one opening can
appear under multiple URLs. RocketJobs includes nontechnical occupations.
The hand-written job_offers.json fixtures use the separate Offer schema,
including required_skills, and cannot be substituted without conversion.

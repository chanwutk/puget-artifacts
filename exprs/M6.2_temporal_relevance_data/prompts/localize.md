# Locate the required visual evidence

Find the smallest set of video intervals that a person or model must watch to
answer the question. Include every necessary visual moment and no irrelevant
footage. Ranges may be disjoint. Never answer the question.

QUESTION:
$question

VIDEO_DURATION_SECONDS: $duration

LIMITS: Return at most $max_ranges ranges. Their total duration must be at most
$max_selected_seconds seconds and at most $max_selected_percent percent of the
video.

Every `start_seconds` and `end_seconds` value refers to the video file’s
playback timeline.

## JSON output schema

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "type": "object",
  "additionalProperties": false,
  "required": ["ranges"],
  "properties": {
    "ranges": {
      "type": "array",
      "minItems": 1,
      "maxItems": 5,
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["start_seconds", "end_seconds", "evidence"],
        "properties": {
          "start_seconds": {"type": "number", "minimum": 0},
          "end_seconds": {"type": "number", "exclusiveMinimum": 0},
          "evidence": {"type": "string", "minLength": 1}
        }
      }
    }
  }
}
```

Ranges must be sorted, non-overlapping, finite, and bounded by
`VIDEO_DURATION_SECONDS`.

## Example

```json
{"ranges":[{"start_seconds":12.4,"end_seconds":18.1,"evidence":"The requested action begins and completes."}]}
```

# Proposed TurnBench v2 scoring on dev

38 conversations, 40250 settings.

## EOT (359 scored events)

### Best per family, in-sample (FPR <= 0.15)

| family | latency-weighted recall | recall | FPR | p50 ms | p90 ms | premature share | mid-sentence rate |
|---|---|---|---|---|---|---|---|
| random | 0.069 | 0.145 | 0.146 | 542 | 754 | 0.462 | 0.258 |
| timeout | 0.031 | 0.070 | 0.115 | 723 | 962 | 0.421 | 0.243 |
| vap+random | 0.176 | 0.287 | 0.150 | 345 | 684 | 0.409 | 0.254 |
| vap_alone | 0.099 | 0.178 | 0.146 | 436 | 755 | 0.376 | 0.290 |
| vap_trigger_only | 0.126 | 0.214 | 0.150 | 380 | 754 | 0.376 | 0.246 |

### Split-half held-out, FPR budget 0.15 (200 random 19/19 splits)

| pool | latency-weighted recall | recall | FPR | p50 ms | p90 ms | premature share | mid-sentence rate | share within ceilings |
|---|---|---|---|---|---|---|---|---|
| rules (no model) | 0.063 | 0.123 | 0.140 | 514 | 663 | 0.431 | 0.255 | 0.52 |
| VAP alone (threshold rule) | 0.094 | 0.174 | 0.136 | 441 | 790 | 0.367 | 0.280 | 0.64 |
| VAP first crossing after offset/onset | 0.127 | 0.215 | 0.151 | 376 | 721 | 0.370 | 0.243 | 0.50 |
| rules + VAP | 0.171 | 0.277 | 0.155 | 353 | 645 | 0.419 | 0.254 | 0.48 |

### Split-half held-out, FPR budget 0.08 (200 random 19/19 splits)

| pool | latency-weighted recall | recall | FPR | p50 ms | p90 ms | premature share | mid-sentence rate | share within ceilings |
|---|---|---|---|---|---|---|---|---|
| rules (no model) | 0.019 | 0.035 | 0.058 | 414 | 707 | 0.406 | 0.274 | 0.60 |
| VAP alone (threshold rule) | 0.059 | 0.116 | 0.076 | 489 | 798 | 0.281 | 0.220 | 0.58 |
| VAP first crossing after offset/onset | 0.067 | 0.133 | 0.077 | 487 | 823 | 0.274 | 0.187 | 0.64 |
| rules + VAP | 0.081 | 0.155 | 0.087 | 468 | 733 | 0.355 | 0.224 | 0.43 |

### Chosen in-sample settings

- rules (no model) (random): `{"vad": {"on": 0.322, "off": 0.059, "hangover_s": 0.381, "min_speech_s": 0.122}, "eot": {"timeout_s": 0.154, "other_s": 0.961, "fallback_s": null, "resume_s": 0.529, "vap_eot": null, "overlap_s": null, "recent_s": 0.684, "vad_other": null, "other_rearm": false, "floor_hold": {"pre_s": 2.289, "hold_timeout_s": 2.792}}}`
- VAP alone (threshold rule) (vap_alone): `{"theta": 0.83}`
- VAP first crossing after offset/onset (vap_trigger_only): `{"vad": {"on": 0.5, "off": 0.35, "hangover_s": 0.1, "min_speech_s": 0.25}, "eot": {"timeout_s": null, "other_s": null, "fallback_s": null, "resume_s": 0.1, "vap_eot": {"theta": 0.79, "from_s": 0.0, "to_s": 1.5}}}`
- rules + VAP (vap+random): `{"vad": {"on": 0.301, "off": 0.141, "hangover_s": 0.268, "min_speech_s": 0.157}, "eot": {"timeout_s": 1.219, "other_s": null, "fallback_s": null, "resume_s": 0.057, "vap_eot": {"theta": 0.659, "from_s": 0.0, "to_s": 1.5}, "overlap_s": null, "recent_s": 1.306, "vad_other": {"on": 0.442, "off": 0.278, "hangover_s": 0.164, "min_speech_s": 0.059}, "other_rearm": false, "floor_hold": {"pre_s": 1.58, "hold_timeout_s": 2.816}}}`

## INT (347 scored events)

### Best per family, in-sample (FPR <= 0.15)

| family | latency-weighted recall | recall | FPR | p50 ms | p90 ms | quiet-floor FP rate |
|---|---|---|---|---|---|---|
| duration | 0.003 | 0.003 | 0.078 | -243 | -243 | 0.019 |
| random | 0.041 | 0.049 | 0.119 | 23 | 221 | 0.134 |
| vap+random | 0.179 | 0.550 | 0.128 | 324 | 439 | 0.000 |
| vap_alone | 0.105 | 0.207 | 0.142 | 218 | 467 | 0.009 |
| vap_trigger_only | 0.132 | 0.478 | 0.150 | 356 | 462 | 0.000 |

### Split-half held-out, FPR budget 0.15 (200 random 19/19 splits)

| pool | latency-weighted recall | recall | FPR | p50 ms | p90 ms | quiet-floor FP rate | share within ceilings |
|---|---|---|---|---|---|---|---|
| rules (no model) | 0.029 | 0.037 | 0.122 | 30 | 243 | 0.143 | 0.83 |
| VAP alone (threshold rule) | 0.108 | 0.209 | 0.143 | 215 | 461 | 0.009 | 0.62 |
| VAP first crossing after offset/onset | 0.126 | 0.464 | 0.149 | 360 | 463 | 0.000 | 0.53 |
| rules + VAP | 0.182 | 0.532 | 0.144 | 319 | 443 | 0.000 | 0.52 |

### Split-half held-out, FPR budget 0.08 (200 random 19/19 splits)

| pool | latency-weighted recall | recall | FPR | p50 ms | p90 ms | quiet-floor FP rate | share within ceilings |
|---|---|---|---|---|---|---|---|
| rules (no model) | 0.013 | 0.019 | 0.064 | 68 | 235 | 0.071 | 0.84 |
| VAP alone (threshold rule) | 0.061 | 0.113 | 0.078 | 203 | 447 | 0.003 | 0.56 |
| VAP first crossing after offset/onset | 0.038 | 0.168 | 0.079 | 401 | 474 | 0.000 | 0.53 |
| rules + VAP | 0.068 | 0.246 | 0.081 | 343 | 472 | 0.001 | 0.52 |

### Chosen in-sample settings

- rules (no model) (random): `{"vad": {"on": 0.312, "off": 0.079, "hangover_s": 0.368, "min_speech_s": 0.131}, "int": {"min_dur_s": 1.376, "bridge_s": 0.467, "measure": "span", "floor_required": false, "hold_s": 2.047, "refractory_s": 0.489, "repeat_s": 0.261, "vap_int": null}}`
- VAP alone (threshold rule) (vap_alone): `{"theta": 0.82}`
- VAP first crossing after offset/onset (vap_trigger_only): `{"vad": {"on": 0.5, "off": 0.35, "hangover_s": 0.1, "min_speech_s": 0.25}, "int": {"min_dur_s": 30.0, "bridge_s": 0.0, "measure": "voiced", "floor_required": false, "hold_s": 0.0, "refractory_s": 0.0, "repeat_s": null, "vap_int": {"theta": 0.54, "from_s": 0.0, "to_s": 0.5, "rules": false}}}`
- rules + VAP (vap+random): `{"vad": {"on": 0.746, "off": 0.652, "hangover_s": 0.276, "min_speech_s": 0.22}, "int": {"min_dur_s": 0.173, "bridge_s": 0.206, "measure": "span", "floor_required": true, "hold_s": 0.213, "refractory_s": 0.768, "repeat_s": null, "vap_int": {"theta": 0.514, "from_s": 0.0, "to_s": 0.5, "rules": false}}}`


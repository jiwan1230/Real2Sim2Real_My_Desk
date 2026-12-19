Implemented both files in the requested directory.

- `key_monitor.py` — 263 lines, NumPy and standard library only.
- `test_key_monitor.py` — 19 synthetic tests covering all 10 acceptance criteria and additional boundary cases.

**Results: 19 passed, 0 failed.**

Progressive slip was detected at 2.35 s, with 2.1 mm drift and 3.9 mm predicted displacement. An additional 1,000 seeded noisy trials produced zero false alarms.

### Rule interpretations

- Missing observations return `UNKNOWN` immediately, becoming `occluded` after 250 ms.
- Prediction requires at least three samples for a robust velocity estimate, preventing startup noise alarms.
- Fob-side checking uses the permitted world-z criterion.
- Actual slip recovers to `S2_look`. Occupied hooks recover to `S4_carry`.
- Acquisition and verification return `UNKNOWN` while their timing conditions are pending.

**Environment limitation:** Both files compile under Python 3.12.3. The full tests ran under Python 3.10.12 with NumPy 2.2.6 because the available Python 3.12 runtime lacks NumPy.
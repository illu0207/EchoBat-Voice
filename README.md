# EchoBat Voice

Source listing for the EE3662 group report. The three directories retain the layout of the team build. Each includes the tests that accompanied that module.

| Report section | Where to read the code |
| --- | --- |
| II. Spoken commands | [Weighted SVM](02_Voice/echobat/weighted_voice.py), [dynamic features](02_Voice/echobat/dynamic_voice.py), [temporal features](02_Voice/echobat/temporal_voice.py) |
| III. Maze and echoes | [Scan](01_Game_DSP/echobat/voice_sonar.py), [simulated channel](01_Game_DSP/echobat/dsp/channel.py), [receiver](01_Game_DSP/echobat/dsp/hybrid.py), [map](01_Game_DSP/echobat/mapping.py) |
| IV. Gesture attacks | [Landmarks](03_Gesture/gesture/landmark_detector.py), [voting and attack state](03_Gesture/gesture/temporal.py) |

Start with [the game loop](01_Game_DSP/night_dive.py) to see how the modules interact. The [Python dependencies](01_Game_DSP/requirements.txt) belong to the team build.

This source listing is for code review. To play the game, use the separate Windows distribution. This directory omits player profiles, recordings, trained model files, graphics, audio assets and compiled libraries. Some tests require those resources. It contains the game implementation and its bundled tests. The separate research data and offline training experiments are outside this listing.

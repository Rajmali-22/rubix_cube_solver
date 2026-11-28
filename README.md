# Rubik's Cube Solver: Camera to Robot

An end-to-end Rubik's cube solver. You show each face of a scrambled cube to a camera, the backend reads the sticker colours and computes a solution with **Kociemba's two-phase algorithm**, and the moves are sent over Wi-Fi to an **ESP32** that turns six stepper motors, one per face.

```
 Browser (React + Three.js)            Backend (FastAPI, port 5000)          ESP32 (WebSocket, port 81)
 ──────────────────────────            ────────────────────────────          ──────────────────────────
 webcam frame ──POST /detect──────────> OpenCV: find 3×3 grid,
                                        HSV colour matching
 3D cube preview <──── 9 colours ──────┘
 all 6 faces ───POST /solve───────────> kociemba.solve()
 animated solution <── move list ──────┘
 move list ───────────────────WebSocket──────────────────────────────────> 6 steppers (U R F D L B)
 progress bar <────────────────────────────────────── PROGRESS / COMPLETE ──┘
```

## How it works

**Colour detection** ([`backend/main.py`](backend/main.py)). Each frame is blurred, run through OpenCV's Canny edge detector and searched for square contours of a sensible size and aspect ratio. When nine stickers are found they are sorted into a 3×3 grid. Otherwise the backend falls back to a fixed grid in the centre of the frame. The centre of each sticker is matched against HSV ranges for white, yellow, red (two hue ranges, since red wraps around), orange, blue and green.

**Solving.** The 54 colours are mapped to face letters (U, R, F, D, L, B) and passed to the [`kociemba`](https://pypi.org/project/kociemba/) solver, which usually returns a solution of about 20 moves.

**Frontend** ([`frontend/index.html`](frontend/index.html)). A single page built with React, Tailwind CSS and Three.js. It captures webcam frames, shows the detected faces on a 3D cube, animates the solution and talks to the robot. The libraries are bundled in `frontend/lib/`, so it works without internet access.

**Robot firmware** ([`firmware/cube_solver_esp32/cube_solver_esp32.ino`](firmware/cube_solver_esp32/cube_solver_esp32.ino)). The ESP32 runs a WebSocket server on port 81 and receives a `SOLVE` message with the move list. Each move turns one stepper motor 90° (400 steps at 1/8 microstepping), and the board reports `PROGRESS` after every move and `COMPLETE` at the end. A shared enable pin powers the drivers only while solving.

## Running it

**Backend**

```bash
pip install fastapi uvicorn opencv-python numpy pillow kociemba
python backend/main.py          # serves on http://localhost:5000
```

**Frontend.** Open `frontend/index.html` in a browser and allow camera access.

**Robot**

1. Install the `WebSockets` (Markus Sattler) and `ArduinoJson` libraries in the Arduino IDE.
2. In the `.ino` file, set your Wi-Fi name and password. Also enable the `#include <WebSocketsServer.h>` line, which is commented out.
3. Flash the ESP32 and note the IP address it prints on the serial monitor.
4. Put that address in the `ws://` URL in `frontend/index.html`.

**Quick API check**

```bash
python reproduce_issue.py       # posts a solved cube to /solve
```

## Motor pin map (ESP32)

| Face | STEP | DIR |
|---|---|---|
| U | 13 | 12 |
| R | 14 | 27 |
| F | 26 | 25 |
| D | 33 | 32 |
| L | 15 | 2 |
| B | 4 | 5 |
| Enable (all) | 23 | |

The full system design is described in [`RubixCubeSolver_Architecture.docx`](RubixCubeSolver_Architecture.docx).

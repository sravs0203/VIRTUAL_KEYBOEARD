import math
import os
import time
from collections import Counter, deque

import cv2
import mediapipe as mp
from pynput.keyboard import Controller, Key

# ---------------- settings ----------------
SEND_TO_SYSTEM = True   # True = type into the app in focus (Notepad etc.)
PINCH_ON = 0.35         # pinch counts when ratio is below this
PINCH_OFF = 0.50        # fingers must open wider than this to re-arm
CONFIRM_FRAMES = 2      # pinch must be held this many frames
COOLDOWN = 0.45         # seconds between two key presses
SMOOTH = 0.5            # 0-1, lower = smoother but slower pointer
FW, FH = 960, 540       # display size
# ------------------------------------------

kb = Controller()
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

rows = ["QWERTYUIOP", "ASDFGHJKL", "ZXCVBNM"]
W, H, GAP, X0, Y0 = 60, 60, 8, 130, 170
keys = []
for r, row in enumerate(rows):
    for c, ch in enumerate(row):
        keys.append((ch, X0 + c * (W + GAP) + r * 30, Y0 + r * (H + GAP), W, H))
ky = Y0 + 3 * (H + GAP)
keys.append(("SPACE", X0 + 100, ky, 330, H))
keys.append(("DEL", X0 + 450, ky, 130, H))


# ---------- word suggestions (unique feature) ----------
WORDS = list(dict.fromkeys("""the be to of and a in that have i it for not on with he as you do
at this but his by from they we say her she or an will my one all would there their what so up out
if about who get which go me when make can like time no just him know take people into year your
good some could them see other than then now look only come its over think also back after use two
how our work first well way even new want because any these give day most us hello thanks please
yes okay help name love home friend phone number morning night welcome sorry computer project hand
gesture keyboard typing camera python program student college engineering great happy today
tomorrow where why with without write really right thank thing things should school search send
message meet meeting hope hear heart late later learn light little long made many may more much
must need never next nice night old once open own part place play put read real said same see
show small start still such tell their think three through too try turn under very wait water
while white whole world year young""".split()))
SUG_Y, SUG_H, SUG_W = 118, 42, 220
sug_boxes = []


def get_suggestions(text):
    prefix = text.split(" ")[-1].lower()
    if not prefix:
        return []
    return [w for w in WORDS if w.startswith(prefix) and w != prefix][:3]


def key_at(px, py):
    for label, x, y, w, h in keys + sug_boxes:
        if x < px < x + w and y < py < y + h:
            return label
    return None


def press(label, text):
    if label.startswith("SUG:"):
        word = label[4:]
        prefix = text.split(" ")[-1]
        if SEND_TO_SYSTEM:
            for _ in prefix:
                kb.tap(Key.backspace)
            kb.type(word + " ")
        return text[:len(text) - len(prefix)] + word.upper() + " "
    if label == "SPACE":
        text += " "
        if SEND_TO_SYSTEM:
            kb.tap(Key.space)
    elif label == "DEL":
        text = text[:-1]
        if SEND_TO_SYSTEM:
            kb.tap(Key.backspace)
    else:
        text += label
        if SEND_TO_SYSTEM:
            kb.tap(label.lower())
    return text


cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

text = ""
state = "open"            # "open" or "closed" (pinch)
closed_frames = 0
last_press = 0.0
history = deque(maxlen=12)  # keys hovered BEFORE the pinch started
sx = sy = None             # smoothed fingertip
flash_key, flash_until = None, 0.0

with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7,
                    min_tracking_confidence=0.6) as hands:
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(cv2.flip(frame, 1), (FW, FH))
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        now = time.time()

        sug_boxes[:] = [("SUG:" + w, X0 + i * (SUG_W + 10), SUG_Y, SUG_W, SUG_H)
                        for i, w in enumerate(get_suggestions(text))]
        hover, ratio = None, None
        if res.multi_hand_landmarks:
            hand = res.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)
            lm = hand.landmark

            def pt(i):
                return lm[i].x * FW, lm[i].y * FH

            ix, iy = pt(8)
            tx, ty = pt(4)
            wx, wy = pt(0)
            mx, my = pt(9)
            hand_size = math.hypot(wx - mx, wy - my) or 1.0
            # pinch distance relative to hand size -> works at any distance
            ratio = math.hypot(ix - tx, iy - ty) / hand_size

            if sx is None:
                sx, sy = ix, iy
            else:
                sx += SMOOTH * (ix - sx)
                sy += SMOOTH * (iy - sy)
            hover = key_at(sx, sy)
            cv2.circle(frame, (int(sx), int(sy)), 10, (0, 255, 255), -1)
        else:
            sx = sy = None

        # ---------- pinch state machine ----------
        if ratio is None:                      # no hand: reset everything
            state, closed_frames = "open", 0
            history.clear()
        elif state == "open":
            history.append(hover)              # remember where the finger was
            if ratio < PINCH_ON:
                closed_frames += 1
                if closed_frames >= CONFIRM_FRAMES:
                    state = "closed"
                    # key the finger rested on just BEFORE the pinch began
                    older = list(history)[:-(CONFIRM_FRAMES + 2)]
                    seen = Counter(k for k in older if k)
                    key = seen.most_common(1)[0][0] if seen else hover
                    valid = key and (not key.startswith("SUG:") or key in [b[0] for b in sug_boxes])
                    if valid and now - last_press > COOLDOWN:
                        text = press(key, text)
                        last_press = now
                        flash_key, flash_until = key, now + 0.25
            else:
                closed_frames = 0
        else:                                  # state == "closed"
            if ratio > PINCH_OFF:
                state, closed_frames = "open", 0
                history.clear()

        # ---------- draw keyboard ----------
        for label, x, y, kw, kh in keys + sug_boxes:
            if label == flash_key and now < flash_until:
                color = (0, 200, 0)
            elif label == hover:
                color = (255, 144, 30)
            else:
                color = (60, 60, 60)
            cv2.rectangle(frame, (x, y), (x + kw, y + kh), color, -1)
            cv2.rectangle(frame, (x, y), (x + kw, y + kh), (255, 255, 255), 2)
            shown = label[4:] if label.startswith("SUG:") else label
            cv2.putText(frame, shown, (x + 10, y + kh // 2 + 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.9 if len(shown) == 1 else 0.7, (255, 255, 255), 2)

        cv2.rectangle(frame, (X0, 40), (X0 + 700, 110), (0, 0, 0), -1)
        cv2.putText(frame, text[-20:], (X0 + 10, 92),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        status = "PINCHED" if state == "closed" else ("ready" if ratio else "no hand")
        if ratio is not None:
            status += "  pinch=%.2f (need < %.2f)" % (ratio, PINCH_ON)
        cv2.putText(frame, status, (X0, FH - 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 255), 2)

        cv2.imshow("Gesture Keyboard", frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            break

cap.release()
cv2.destroyAllWindows()
"""
Flappy Bird - Dieu khien bang cử chỉ VUOT LEN
===============================================
Yeu cau: pip install opencv-python mediapipe pygame numpy

Cach choi:
  - VUOT TAY LEN nhanh  → Chim bay len (flap)
  - SPACE               → Du phong
  - ESC                 → Thoat
"""

import cv2
import pygame
import numpy as np
import sys, random, math, threading, time
from collections import deque

# ── Import MediaPipe ──────────────────────────────────────────────────────────
_hands_mod = None
_MP_OK     = False

try:
    import mediapipe as mp
    _hands_mod = mp.solutions.hands
    _MP_OK     = True
    print("[MediaPipe] OK - mp.solutions.hands")
except AttributeError:
    pass

if not _MP_OK:
    try:
        from mediapipe.python.solutions import hands as _h
        _hands_mod = _h
        _MP_OK     = True
        print("[MediaPipe] OK - mediapipe.python.solutions.hands")
    except Exception as e:
        print(f"[MediaPipe] Khong tim thay: {e}")

# ─── CONFIG ──────────────────────────────────────────────────────────────────
GAME_W, GAME_H = 480, 640
FPS            = 60

SKY_TOP  = (112, 197, 255)
SKY_BOT  = (178, 235, 255)
GND_COL  = (222, 184, 135)
PIPE_COL = (83,  189, 75)
PIPE_DRK = (55,  140, 45)
WHITE    = (255, 255, 255)
BLACK    = (0,   0,   0)
YELLOW   = (255, 220, 50)
ORANGE   = (255, 160, 20)
RED      = (220, 60,  60)
GRAY     = (180, 180, 180)
GREEN    = (80,  220, 100)
CYAN     = (80,  220, 255)

GRAVITY       = 0.45
FLAP_STR      = -9.5
PIPE_SPEED    = 3.2
PIPE_GAP      = 155
PIPE_INTERVAL = 1500

# ─── SWIPE DETECTOR ──────────────────────────────────────────────────────────
# Phat hien vuot len: theo doi vi tri ban tay trong N frame gan nhat
# Neu ban tay di chuyen len (y giam) du nhanh -> flap
SWIPE_THRESHOLD = 0.025  # nguong dich chuyen y giua 2 frame lien tiep
SWIPE_COOLDOWN  = 0.15   # giay cooldown


class GestureDetector:
    def __init__(self):
        self.swipe_up  = False   # True trong 1 frame khi phat hien vuot len
        self.hand_y    = None    # vi tri y hien tai (0..1)
        self.running   = True
        self._lock     = threading.Lock()

        self._prev_y     = None  # vi tri y frame truoc
        self._last_swipe = 0.0

        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self._mp = None
        if _MP_OK:
            try:
                self._mp = _hands_mod.Hands(
                    max_num_hands=1,
                    min_detection_confidence=0.7,
                    min_tracking_confidence=0.6,
                )
            except Exception as e:
                print(f"[Hands init] {e}")

        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            frame = cv2.flip(frame, 1)
            hand_y_now = None

            if self._mp:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = self._mp.process(rgb)
                if res.multi_hand_landmarks:
                    # Dung diem giua long ban tay (landmark 9) lam diem theo doi
                    lm = res.multi_hand_landmarks[0].landmark
                    hand_y_now = lm[9].y   # 0 = tren, 1 = duoi
            else:
                # Fallback: dung trung tam vung da
                hand_y_now = self._skin_center_y(frame)

            detected_swipe = False

            if hand_y_now is not None:
                # So sanh TRUC TIEP voi frame truoc -> phan ung tuc thi
                if self._prev_y is not None:
                    dy  = self._prev_y - hand_y_now   # duong = tay di len
                    now = time.time()
                    if dy > SWIPE_THRESHOLD and (now - self._last_swipe) > SWIPE_COOLDOWN:
                        detected_swipe   = True
                        self._last_swipe = now
                self._prev_y = hand_y_now

            with self._lock:
                self.swipe_up = detected_swipe
                self.hand_y   = hand_y_now

    @staticmethod
    def _skin_center_y(frame):
        hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (0,20,70), (20,255,255))
        m    = cv2.moments(mask)
        if m["m00"] > 5000:
            return (m["m01"] / m["m00"]) / frame.shape[0]
        return None

    def get(self):
        with self._lock:
            s = self.swipe_up
            self.swipe_up = False   # chi doc 1 lan
            return s, self.hand_y

    def stop(self):
        self.running = False
        self.cap.release()
        if self._mp:
            self._mp.close()


# ─── BIRD ─────────────────────────────────────────────────────────────────────
class Bird:
    R = 22
    def __init__(self):
        self.x = GAME_W // 4
        self.reset()

    def reset(self):
        self.y = GAME_H // 2
        self.vel = 0
        self.angle = 0
        self.flap_anim = 0

    def flap(self):
        self.vel = FLAP_STR
        self.flap_anim = 8

    def update(self):
        self.vel   += GRAVITY
        self.vel    = max(-14, min(self.vel, 14))
        self.y     += self.vel
        self.angle  = max(-30, min(self.vel * 3.5, 90))
        if self.flap_anim > 0:
            self.flap_anim -= 1

    def draw(self, surf):
        cx, cy = int(self.x), int(self.y)
        R = self.R
        ar = math.radians(-self.angle)
        pygame.draw.circle(surf, YELLOW, (cx,cy), R)
        pygame.draw.circle(surf, ORANGE, (cx,cy), R, 3)
        ex = int(cx + R*0.45*math.cos(ar))
        ey = int(cy - R*0.45*math.sin(ar) - 4)
        pygame.draw.circle(surf, WHITE, (ex,ey), 7)
        pygame.draw.circle(surf, BLACK, (ex+1,ey), 4)
        bx = int(cx + R*0.85*math.cos(ar))
        by = int(cy - R*0.85*math.sin(ar))
        pts = [(bx,by),
               (bx+12*math.cos(ar+0.3), by-12*math.sin(ar+0.3)),
               (bx+12*math.cos(ar-0.3), by-12*math.sin(ar-0.3))]
        pygame.draw.polygon(surf, ORANGE, [(int(p[0]),int(p[1])) for p in pts])
        wo = math.sin(pygame.time.get_ticks()*0.02)*6 if self.flap_anim > 0 else 2
        pygame.draw.ellipse(surf, (255,180,0),
                            (int(cx-R*0.3)-12, int(cy-wo)-6, 24, 14))

    def rect(self):
        r = self.R - 4
        return pygame.Rect(self.x-r, self.y-r, r*2, r*2)


# ─── PIPE ─────────────────────────────────────────────────────────────────────
class Pipe:
    W = 62
    def __init__(self, x):
        self.x      = x
        self.gap_y  = random.randint(140, GAME_H-140-PIPE_GAP)
        self.passed = False

    def update(self): self.x -= PIPE_SPEED

    def draw(self, surf):
        th = self.gap_y
        by = self.gap_y + PIPE_GAP
        bh = GAME_H - by - 80
        cw, ch = self.W+10, 22
        for (ry, rh, cy) in [(0, th, th-ch), (by, bh, by)]:
            pygame.draw.rect(surf, PIPE_COL, (self.x,    ry, self.W, rh))
            pygame.draw.rect(surf, PIPE_DRK, (self.x,    ry, 4,      rh))
            pygame.draw.rect(surf, PIPE_DRK, (self.x+self.W-4, ry, 4, rh))
            pygame.draw.rect(surf, PIPE_COL, (self.x-5,  cy, cw, ch), border_radius=4)
            pygame.draw.rect(surf, PIPE_DRK, (self.x-5,  cy, 4,  ch))

    def collides(self, r):
        r1 = pygame.Rect(self.x-5, 0,                   self.W+10, self.gap_y)
        r2 = pygame.Rect(self.x-5, self.gap_y+PIPE_GAP, self.W+10, GAME_H)
        return r.colliderect(r1) or r.colliderect(r2)

    def off(self): return self.x + self.W < 0


# ─── HELPERS ──────────────────────────────────────────────────────────────────
def draw_bg(surf):
    for y in range(GAME_H-80):
        t = y/(GAME_H-80)
        c = tuple(int(SKY_TOP[i]+(SKY_BOT[i]-SKY_TOP[i])*t) for i in range(3))
        pygame.draw.line(surf, c, (0,y),(GAME_W,y))

def draw_gnd(surf, off):
    gx = -(int(off)%40)
    pygame.draw.rect(surf, GND_COL, (0,GAME_H-80,GAME_W,80))
    pygame.draw.rect(surf, (180,140,90),(0,GAME_H-80,GAME_W,6))
    for i in range(20):
        x = gx+i*40
        pygame.draw.line(surf,(200,160,110),(x,GAME_H-74),(x+20,GAME_H-74),2)

def txt(surf, font, s, color, cx, y):
    r = font.render(s, True, color)
    surf.blit(r, (cx - r.get_width()//2, y))

# ─── Ve indicator vi tri tay ──────────────────────────────────────────────────
def draw_hand_indicator(surf, hand_y, just_swiped, font_sm):
    """
    Thanh nho o ben trai man hinh hien thi vi tri tay theo chieu doc.
    Khi vuot len -> flash hieu ung.
    """
    bar_x  = 8
    bar_y  = 80
    bar_h  = GAME_H - 200
    bar_w  = 14

    # Nen thanh
    pygame.draw.rect(surf, (30,30,30,180), (bar_x, bar_y, bar_w, bar_h), border_radius=7)
    pygame.draw.rect(surf, GRAY,           (bar_x, bar_y, bar_w, bar_h), 2, border_radius=7)

    if hand_y is not None:
        dot_y = int(bar_y + hand_y * bar_h)
        dot_y = max(bar_y+8, min(dot_y, bar_y+bar_h-8))
        color = CYAN if just_swiped else WHITE
        pygame.draw.circle(surf, color, (bar_x + bar_w//2, dot_y), 8)

    # Mui ten len nho
    ax = bar_x + bar_w//2
    for i, ay in enumerate([bar_y - 22, bar_y - 36]):
        alpha = 255 if just_swiped else 120
        c = GREEN if just_swiped else GRAY
        pygame.draw.polygon(surf, c, [
            (ax,       ay - 8),
            (ax - 7,   ay + 2),
            (ax + 7,   ay + 2),
        ])

    label = font_sm.render("Vuot", True, GRAY)
    surf.blit(label, (bar_x - 2, bar_y - 58))
    label2 = font_sm.render("len", True, GRAY)
    surf.blit(label2, (bar_x + 1, bar_y - 42))


# ─── MAIN ─────────────────────────────────────────────────────────────────────
def main():
    pygame.init()
    screen = pygame.display.set_mode((GAME_W, GAME_H))
    pygame.display.set_caption("Flappy Bird - Swipe Up")
    clock = pygame.time.Clock()

    fb = pygame.font.SysFont("Arial", 52, bold=True)
    fm = pygame.font.SysFont("Arial", 28, bold=True)
    fs = pygame.font.SysFont("Arial", 20)

    print("Dang khoi dong camera...")
    det = GestureDetector()
    time.sleep(1.0)
    print("San sang! Vuot tay len de dieu khien chim.")

    bird   = Bird()
    pipes  = []
    score  = 0
    best   = 0
    goff   = 0.0
    lpipe  = pygame.time.get_ticks() - PIPE_INTERVAL + 1200
    state  = "menu"

    swipe_flash = 0   # dem frame hieu ung flash khi vuot

    while True:
        clock.tick(FPS)

        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                det.stop(); pygame.quit(); sys.exit()
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    det.stop(); pygame.quit(); sys.exit()
                if ev.key == pygame.K_SPACE:
                    if state == "menu":
                        state = "playing"; lpipe = pygame.time.get_ticks()
                    elif state == "playing":
                        bird.flap()
                    elif state == "dead":
                        bird.reset(); pipes.clear(); score=0
                        lpipe = pygame.time.get_ticks(); state = "playing"

        swipe, hand_y = det.get()

        if swipe:
            swipe_flash = 12   # hien thi hieu ung 12 frame
            if state == "menu":
                state = "playing"; lpipe = pygame.time.get_ticks()
            elif state == "playing":
                bird.flap()
            elif state == "dead":
                bird.reset(); pipes.clear(); score=0
                lpipe = pygame.time.get_ticks(); state = "playing"

        if swipe_flash > 0:
            swipe_flash -= 1

        if state == "playing":
            bird.update()
            goff += PIPE_SPEED
            now = pygame.time.get_ticks()
            if now - lpipe > PIPE_INTERVAL:
                pipes.append(Pipe(GAME_W+10)); lpipe = now
            for p in pipes:
                p.update()
                if not p.passed and p.x+p.W < bird.x:
                    p.passed=True; score+=1; best=max(best,score)
                if p.collides(bird.rect()):
                    state="dead"
            pipes=[p for p in pipes if not p.off()]
            if bird.y+bird.R >= GAME_H-80 or bird.y-bird.R <= 0:
                state="dead"

        # ── VE ────────────────────────────────────────────────────────────
        draw_bg(screen)
        for p in pipes: p.draw(screen)
        draw_gnd(screen, goff)
        bird.draw(screen)

        # Hieu ung flash khi vuot (vien sang chop)
        if swipe_flash > 0:
            alpha = int(180 * swipe_flash / 12)
            flash = pygame.Surface((GAME_W, GAME_H), pygame.SRCALPHA)
            flash.fill((80, 220, 255, alpha))
            screen.blit(flash, (0,0))

        # Diem
        shd = fb.render(str(score), True, (60,60,60))
        sc  = fb.render(str(score), True, WHITE)
        screen.blit(shd,(GAME_W//2-sc.get_width()//2+2,32))
        screen.blit(sc, (GAME_W//2-sc.get_width()//2,  30))

        # Indicator tay ben trai
        draw_hand_indicator(screen, hand_y, swipe_flash > 0, fs)

        if state == "menu":
            ov = pygame.Surface((380,230), pygame.SRCALPHA)
            ov.fill((0,0,0,145))
            screen.blit(ov,(GAME_W//2-190, GAME_H//2-120))
            txt(screen, fb, "FLAPPY BIRD",          YELLOW, GAME_W//2, GAME_H//2-110)
            txt(screen, fm, "Vuot tay LEN de bay!", WHITE,  GAME_W//2, GAME_H//2-45)
            txt(screen, fs, "(hoac nhan SPACE)",    GRAY,   GAME_W//2, GAME_H//2+5)
            txt(screen, fs, "ESC = Thoat",          GRAY,   GAME_W//2, GAME_H//2+32)

        if state == "dead":
            ov = pygame.Surface((380,220), pygame.SRCALPHA)
            ov.fill((0,0,0,160))
            screen.blit(ov,(GAME_W//2-190, GAME_H//2-110))
            txt(screen, fb, "GAME OVER",                       RED,    GAME_W//2, GAME_H//2-100)
            txt(screen, fm, f"Diem: {score}   Ky luc: {best}", YELLOW, GAME_W//2, GAME_H//2-35)
            txt(screen, fm, "Vuot len / SPACE choi lai",       WHITE,  GAME_W//2, GAME_H//2+10)

        pygame.display.flip()


if __name__ == "__main__":
    main()
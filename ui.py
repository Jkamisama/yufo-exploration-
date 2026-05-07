"""
Side-panel rendering: title, live stats for both drones, mini coverage
graph, status banner, and stacked buttons.
"""

import pygame
from config import (
    PANEL_W, PANEL_BG, PANEL_TXT, PANEL_DIM, PANEL_AI, PANEL_FBE,
    BTN_BG, BTN_BG_HOV, BTN_TXT, MAP_W, WIN_H,
)


class Button:
    def __init__(self, rect, label, key=None):
        self.rect = pygame.Rect(rect)
        self.label = label
        self.key = key
        self.hover = False

    def draw(self, surf, font):
        col = BTN_BG_HOV if self.hover else BTN_BG
        pygame.draw.rect(surf, col, self.rect, border_radius=6)
        pygame.draw.rect(surf, (90, 100, 130), self.rect, 1, border_radius=6)
        ts = font.render(self.label, True, BTN_TXT)
        tr = ts.get_rect(center=self.rect.center)
        surf.blit(ts, tr)

    def handle(self, mpos, mdown):
        self.hover = self.rect.collidepoint(mpos)
        return self.hover and mdown


class Panel:
    def __init__(self):
        self.x = MAP_W
        self.font_title = pygame.font.SysFont("Helvetica", 22, bold=True)
        self.font_sub   = pygame.font.SysFont("Helvetica", 12)
        self.font_h     = pygame.font.SysFont("Helvetica", 16, bold=True)
        self.font       = pygame.font.SysFont("Menlo", 13)
        self.font_btn   = pygame.font.SysFont("Helvetica", 14, bold=True)
        self.font_status= pygame.font.SysFont("Helvetica", 18, bold=True)

        # Buttons (stacked vertically)
        bx = self.x + 20
        bw = PANEL_W - 40
        bh = 32
        gap = 8
        by = WIN_H - (bh * 6 + gap * 5) - 14
        self.buttons = {
            "start":      Button((bx, by + (bh + gap) * 0, bw, bh), "START / PAUSE"),
            "reset":      Button((bx, by + (bh + gap) * 1, bw, bh), "RESET"),
            "regen":      Button((bx, by + (bh + gap) * 2, bw, bh), "REGENERATE MAP (R)"),
            "frontiers":  Button((bx, by + (bh + gap) * 3, bw, bh), "TOGGLE FRONTIERS"),
            "paths":      Button((bx, by + (bh + gap) * 4, bw, bh), "TOGGLE PATHS"),
            "save":       Button((bx, by + (bh + gap) * 5, bw, bh), "SAVE GRAPH"),
        }

    def _row(self, surf, x, y, label, value, color=PANEL_TXT):
        ls = self.font.render(label, True, PANEL_DIM)
        vs = self.font.render(value, True, color)
        surf.blit(ls, (x, y))
        surf.blit(vs, (x + 110, y))

    def draw(self, surf, ai, fbe, status, fps):
        # background
        pygame.draw.rect(surf, PANEL_BG, (self.x, 0, PANEL_W, WIN_H))
        pygame.draw.line(surf, (60, 65, 90), (self.x, 0), (self.x, WIN_H), 1)

        x = self.x + 16
        y = 14
        surf.blit(self.font_title.render("YUFO Exploration Sim", True, PANEL_TXT), (x, y))
        y += 26
        surf.blit(self.font_sub.render("Bennett University | CSET-306", True, PANEL_DIM), (x, y))
        y += 22

        # AI block
        surf.blit(self.font_h.render("YUFO (AI) — Blue", True, PANEL_AI), (x, y))
        y += 22
        self._row(surf, x, y, "Coverage:",   f"{ai.last_cov*100:5.1f}%", PANEL_AI); y += 18
        self._row(surf, x, y, "Steps:",      f"{ai.steps}");              y += 18
        self._row(surf, x, y, "Frontiers:",  f"{ai.frontier_count}");     y += 18
        self._row(surf, x, y, "Path length:",f"{len(ai.path)}");          y += 18
        self._row(surf, x, y, "Replans:",    f"{ai.replans}");            y += 22

        # FBE block
        surf.blit(self.font_h.render("STANDARD (FBE) — Red", True, PANEL_FBE), (x, y))
        y += 22
        self._row(surf, x, y, "Coverage:",   f"{fbe.last_cov*100:5.1f}%", PANEL_FBE); y += 18
        self._row(surf, x, y, "Steps:",      f"{fbe.steps}");              y += 18
        self._row(surf, x, y, "Frontiers:",  f"{fbe.frontier_count}");     y += 18
        self._row(surf, x, y, "Path length:",f"{len(fbe.path)}");          y += 18
        self._row(surf, x, y, "Replans:",    f"{fbe.replans}");            y += 14

        # Mini coverage graph
        gx, gy, gw, gh = x, y + 6, PANEL_W - 32, 100
        pygame.draw.rect(surf, (30, 32, 44), (gx, gy, gw, gh))
        pygame.draw.rect(surf, (70, 75, 100), (gx, gy, gw, gh), 1)
        # gridlines
        for f in (0.25, 0.5, 0.75):
            yy = int(gy + gh - gh * f)
            pygame.draw.line(surf, (55, 60, 80), (gx, yy), (gx + gw, yy), 1)
        self._plot(surf, ai.coverage_history,  gx, gy, gw, gh, PANEL_AI)
        self._plot(surf, fbe.coverage_history, gx, gy, gw, gh, PANEL_FBE)
        cap = self.font_sub.render("coverage % over time (AI cyan / FBE red)", True, PANEL_DIM)
        surf.blit(cap, (gx, gy + gh + 4))
        y = gy + gh + 22

        # status banner
        st_col = PANEL_TXT
        if "AI WINS"  in status: st_col = PANEL_AI
        if "FBE WINS" in status: st_col = PANEL_FBE
        if status == "PAUSED":   st_col = (255, 200, 80)
        ss = self.font_status.render(status, True, st_col)
        surf.blit(ss, (x, y))

        # buttons
        for b in self.buttons.values():
            b.draw(surf, self.font_btn)

        # fps in corner
        fs = self.font_sub.render(f"{fps:4.0f} fps", True, PANEL_DIM)
        surf.blit(fs, (self.x + PANEL_W - 50, 6))

    def _plot(self, surf, hist, gx, gy, gw, gh, color):
        if len(hist) < 2:
            return
        n = len(hist)
        pts = []
        for i, v in enumerate(hist):
            px = gx + int(i / max(1, n - 1) * (gw - 1))
            py = gy + gh - 1 - int(v * (gh - 2))
            pts.append((px, py))
        pygame.draw.lines(surf, color, False, pts, 2)

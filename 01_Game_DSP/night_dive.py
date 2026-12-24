"""Night Dive front end for the local EchoBat game."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE
sys.path[:0] = [str(BASE.parent/"03_Gesture"), str(BASE)]
os.environ.setdefault("ECHOBAT_DATA_DIR", str(HERE/"userdata"))
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import pygame as pg
from echobat.voice_ui import VoiceApp
from echobat import gothic,vigil,lumen,aurora,dsp_locale
from echobat.command_lab import VoiceLab
from echobat.nocturne import Mixer

class NightDive(VoiceApp):
    def __init__(self, **kw):
        self.rating_enabled=self.show_controls=False
        self.field=None
        self.warm=False
        self.more = False
        self.focus = 0
        super().__init__(**kw)
        self.voice_lab=VoiceLab(self)
        self.mix=Mixer(self)
        self.lab_advanced=False
        self.pair_gap=10
        from echobat.lab_take import LabTake
        self.lab_take=LabTake()
        pg.display.set_caption("EchoBat   /   Night Dive")
        self.rows = [
            ("Start Game",lambda:self.start(False)),
            ("Recorded Audio Mode",lambda:self.start(True)),
            ("DSP Lab",lambda:self.route("lab")),
            ("How to Play",lambda:self.route("help")),
            ("Settings",self.open_settings),
            ("Quit",lambda:setattr(self,"running",False))
        ]
        self.zones = [pg.Rect(34,round(y*840/941),490 if y==401 else 352,67) for y in (321,401,480,559,637,716)]
        if not self.check:
            w,h=pg.display.get_desktop_sizes()[0]
            k=min(1.,(w-45)/1360,(h-92)/840)
            if k<1:
                self.window=pg.display.set_mode((round(1360*k),round(840*k)),pg.RESIZABLE)

    def route(self,scene):
        if scene=='lab':self.lab_advanced=False
        super().route(scene)

    def start(self,offline=None,*,blind=None):
        self.mix.quiet()
        self.voice_lab.reset()
        self.more=False
        self.show_controls=False
        super().start(offline,blind=blind)
        if self.game:self.field=vigil.Field(self)

    def drain(self):
        super().drain()
        if self.field and self.game and not self.game.blind:self.field.scan()

    def help(self):
        vigil.guide_page(self)

    def settings(self):
        super().settings()
        gothic.action(self,'Audio settings','Audio settings',(536,693,259,49),self.mix.toggle,n=19)
        gothic.action(self,'Gesture model','Gesture    /    '+self.team.method,(927,532,344,37),lambda:vigil.method(self))

    def gameplay(self):
        g=self.game
        if self.movie or self.comparing or g.blind or (g.demo and not self.holding()) or not self.field:
            return super().gameplay()
        self.screen.blit(lumen.scenery('undercroft'),(0,0))
        lumen.spores(self.screen,g.elapsed)
        if self.inline_dsp or self.holding():
            lumen.light(self.screen,*self.game_position(g.position),227,(4,13,19))
            self.draw_map()
            self.field.effects()
            self.field.hud()
        else:
            self.field.dsp()
        if self.pause:self.field.pause_menu()

    def results(self):
        if self.game.blind or not self.field:return super().results()
        self.field.report()

    def key(self,event):
        if self.scene=='lab' and self.lab_advanced and event.key==pg.K_ESCAPE and self.path_entry is None:
            self.lab_advanced=False
            return
        if self.scene=='play' and self.field:
            if self.show_controls:
                if event.key==pg.K_ESCAPE:self.show_controls=False
                return
            if self.field.photo:
                if event.key in (pg.K_ESCAPE,pg.K_p,pg.K_TAB):self.field.photo=False
                return
            if not self.pause and not self.demo_menu and not self.movie and not self.comparing:
                if event.key==pg.K_x and not self.game.offline:
                    if not getattr(event,'repeat',False):self.toggle_scan()
                    return
                if event.key==pg.K_TAB and self.inline_dsp:
                    self.field.advanced=False
                    if self.team.blocks is not None:self.microphone.abort_word()
                    self.team.cancel_voice()
                    self.voice_lab.prompt=None
                if self.simple_lab() and event.key in (pg.K_j,pg.K_o,pg.K_SPACE,pg.K_e,pg.K_g):return
        super().key(event)

    def toggle_scan(self):
        g=self.game
        g.scan_muted=not g.scan_muted
        self.microphone.poll(armed=False)
        self.microphone.detector.reset()
        self.field.cues.note('Scan muted   /   Hold O for voice commands' if g.scan_muted else 'Scan listening')

    def holding(self):
        return bool(self.scene=='play' and self.game and getattr(self.game.quest,'awaiting_enter',False))

    def simple_lab(self):
        return (self.scene=='play' and self.field and not self.inline_dsp and not self.field.advanced
                and not self.game.blind and not self.game.demo and not self.movie and not self.comparing)

    def accept_seal(self):
        self.game.quest.confirm()
        self.voice_lab.prompt=None
        self.voice_lab.until=0
        self.microphone.cut(0.)
        self.buttons.clear()

    def menu(self):
        gothic.menu(self)
        aurora.menu(self)

    def switch(self):
        self.more=not self.more
        self.buttons.clear()

    def update(self,seconds):
        if self.lab_take.take is not None:
            self.lab_take.tick(self)
            return
        if (self.holding() or self.simple_lab()) and not self.voice_lab.mode:
            self.drain()
            if self.holding() and self.team.blocks is not None:self.team.cancel_voice()
            self.microphone.poll(armed=False)
            if self.team.cam:self.team.cam.poll()
            self.mix.update(seconds)
            return
        if self.scene=='play' and self.field and self.field.photo:
            self.mix.update(seconds)
            return
        if not self.voice_lab.mode:
            g=self.game
            old=g.position if g else None
            super().update(seconds)
            if g and self.field and self.scene=='play' and not self.pause:
                self.field.update(old)
        self.voice_lab.update()
        self.mix.update(seconds)

    def draw(self):
        translated=(self.scene in ('lab','analysis') or
                    self.scene=='result' and self.field and self.field.audit_page or
                    self.scene=='play' and not self.inline_dsp and not self.pause and
                    not self.holding() and not self.movie and not self.comparing and not self.game.demo)
        token=dsp_locale.active.set(bool(translated))
        try:super().draw()
        finally:dsp_locale.active.reset(token)
        if not self.holding():self.voice_lab.draw()
        if self.mix.panel:self.mix.draw()

    def event(self,event):
        if event.type==pg.WINDOWFOCUSLOST:
            self.mix.focused=False
            self.mix.quiet()
        elif event.type==pg.WINDOWFOCUSGAINED:self.mix.focused=True
        if self.lab_take.take is not None:
            if event.type in (pg.QUIT,pg.WINDOWFOCUSLOST) or (event.type==pg.KEYDOWN and event.key==pg.K_ESCAPE):
                self.lab_take.cancel(self)
            elif event.type==pg.MOUSEBUTTONDOWN and event.button==1:
                btn=self.buttons.get('Cancel recording')
                if btn and btn[0].collidepoint(self.logical_pos(event.pos)):self.lab_take.cancel(self)
            if event.type not in (pg.QUIT,pg.WINDOWFOCUSLOST,pg.VIDEORESIZE):return
        if self.holding() and not self.pause and not self.voice_lab.mode:
            if event.type==pg.KEYDOWN:
                if not getattr(event,'repeat',False):
                    if event.key in (pg.K_RETURN,pg.K_KP_ENTER):self.accept_seal()
                    elif event.key==pg.K_x and not self.game.offline:self.toggle_scan()
                return
            if event.type==pg.MOUSEBUTTONDOWN:
                button=self.buttons.get('Collect crystal')
                if event.button==1 and button and button[0].collidepoint(self.logical_pos(event.pos)):self.accept_seal()
                return
        if self.mix.panel:
            if event.type==pg.KEYDOWN and event.key==pg.K_ESCAPE:self.mix.toggle()
            elif event.type in (pg.QUIT,pg.MOUSEMOTION,pg.MOUSEBUTTONDOWN,pg.VIDEORESIZE):super().event(event)
            return
        if event.type==pg.WINDOWFOCUSLOST and self.warm:
            self.team.stop_hand()
            self.warm=False
        if self.voice_lab.event(event):return
        if self.scene=="menu" and self.path_entry is None:
            if event.type==pg.KEYDOWN:
                if event.key==pg.K_TAB or (self.more and event.key==pg.K_ESCAPE):
                    self.switch()
                    return
                if not self.more:
                    if event.key in (pg.K_DOWN,pg.K_UP):
                        self.focus=(self.focus+(1 if event.key==pg.K_DOWN else -1))%6
                        return
                    if event.key in (pg.K_RETURN,pg.K_KP_ENTER):
                        self.rows[self.focus][1]()
                        return
                elif event.key in (pg.K_RETURN,pg.K_KP_ENTER):
                    return
            if not self.more and event.type==pg.MOUSEMOTION:
                p=self.logical_pos(event.pos)
                for i,r in enumerate(self.zones):
                    if r.collidepoint(p):self.focus=i
        super().event(event)

if __name__=="__main__":
    NightDive().loop()


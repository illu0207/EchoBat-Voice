import unittest
from types import SimpleNamespace
from concurrent.futures import Future
import numpy as np
from echobat.game import Game,BAT_RADIUS,collides
from echobat.controls import Controls,VECTORS,tick_flight
from echobat.voice_game import VoiceGame
def world():
    g=Game.__new__(Game)
    w=np.ones((7,7),bool);w[3,3]=False
    g._maze=SimpleNamespace(walls=w,exit=(5,5))
    g._difficulty=SimpleNamespace(energy=100,regeneration=0)
    g.position=(1.75,1.75)
    g.status='playing';g.health=3;g.energy=100
    g.collisions=g.hit_cooldown=g.elapsed=g.scan_cooldown=g.message_time=0
    g.waves=[]
    return g
class Brake(unittest.TestCase):
    def test_brake(self):
        c=Controls()
        self.addCleanup(c.close)
        for word in VECTORS:
            for dt in (.007,.016,.033,.05,.13):
                g=world()
                c.pending=Future();c.pending.set_result((word,.82))
                for _ in range(100):
                    m=c.move(dt,(0,0),g)
                    tick_flight(g,dt,m,voice_motion=True)
                    self.assertFalse(collides(g._maze,*g.position))
                self.assertTrue(c.stopped)
                self.assertEqual((g.health,g.collisions,g.hit_cooldown),(3,0,0))
    def test_same_wall_keyboard_vs_voice(self):
        for direction in VECTORS.values():
            g=world()
            g.position=tuple(np.array(g.position)+np.array(direction)*(.25-BAT_RADIUS-.001))
            tick_flight(g,.04,direction,voice_motion=True)
            self.assertEqual((g.health,g.collisions,g.hit_cooldown),(3,0,0))
            tick_flight(g,.04,direction)
            self.assertEqual((g.health,g.collisions),(2,1))
    def test_creature_damage(self):
        g=VoiceGame.__new__(VoiceGame)
        g.__dict__.update(world().__dict__)
        g.attack_wait=g.burst=g.monster_hits=0
        g.demo=g.blind=False;g.quest=None;g.options=SimpleNamespace()
        g.fusion=SimpleNamespace(balance=np.zeros(1));g.memory_seconds=2.
        g.crystals=set()
        g.monsters=[SimpleNamespace(position=g.position,stunned=0,update=lambda *x:None)]
        tick_flight(g,.02,(1,0),voice_motion=True)
        self.assertEqual((g.health,g.monster_hits),(2,1))


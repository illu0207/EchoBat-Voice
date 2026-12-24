import unittest
from math import dist
import numpy as np
from night_dive import NightDive,pg
from echobat.controls import tick_flight
from echobat.monsters import center,occluded
from echobat.maze import shortest_route
from echobat.warden import next_step
from verify_route import shoot

class Guard(unittest.TestCase):
    def setUp(self):
        a=self.a=NightDive(check=True,sound=False)
        a.start(True)
        g=self.g=a.game
        q=self.q=g.quest
        g.scan_mode='360°'
        self.route=shortest_route(g._maze)
        g.monsters=[]
        self.place(2)
    def place(self,n):
        q=self.q
        q.progress=n
        self.g.position=center(self.route[self.route.index(q.stations[n])-1])
        self.a.camera=np.array(self.g.position)
    def tearDown(self):
        self.a.team.close()
        self.a.executor.shutdown()
        pg.quit()
    def test_collision_scan_release_and_collect(self):
        g,q=self.g,self.q
        self.assertTrue(q.guardian.active)
        before=g.health
        for _ in range(8):tick_flight(g,.05,np.subtract(q.target,g.position)*4)
        self.assertGreaterEqual(dist(q.target,g.position),.32)
        self.assertEqual(g.health,before)
        self.a.draw()
        g.hand_attack()
        self.assertFalse(q.opened)
        g.attack_wait=0
        self.assertTrue(g.interact())
        shoot(g)
        self.assertIn(-1,q.locks)
        self.a.draw()
        self.a.event(pg.event.Event(pg.KEYDOWN,key=pg.K_j))
        self.assertEqual(q.guardian.shields,1)
        self.assertTrue(q.guardian.active)
        self.assertNotIn(-1,q.locks)
        while g.attack_wait:tick_flight(g,.05,(0,0))
        self.a.event(pg.event.Event(pg.KEYDOWN,key=pg.K_j))
        self.assertEqual(q.guardian.shields,1)
        shoot(g)
        self.a.event(pg.event.Event(pg.KEYDOWN,key=pg.K_j))
        self.assertFalse(q.guardian.active)
        target=q.target
        for _ in range(60):tick_flight(g,.05,np.subtract(target,g.position)*4)
        self.assertEqual(q.progress,3)
        self.assertIsNotNone(q.guardian.defeat)
    def test_expiry_and_cover(self):
        g,q=self.g,self.q
        self.assertTrue(g.interact())
        q.locks[-1]=(q.target,.01)
        tick_flight(g,.03,(0,0))
        self.assertNotIn(-1,q.locks)
        g.hand_attack()
        self.assertFalse(q.opened)
        g.attack_wait=0
        q.locks[-1]=(q.target,3.)
        g.position=next(center(c) for c in self.route if dist(center(c),q.target)<=2.6 and occluded(g._maze,center(c),q.target))
        g.hand_attack()
        self.assertFalse(q.opened)
        self.assertIn('clear path',next_step(self.a))

    def test_warning_hit_and_protection(self):
        g,q=self.g,self.q
        g.interact()
        hp=g.health
        for _ in range(105):tick_flight(g,.05,(0,0))
        self.assertEqual(q.guardian.mark,g.position)
        self.assertEqual(hp,g.health)
        self.a.draw()
        for _ in range(50):tick_flight(g,.05,(0,0))
        self.assertEqual(hp-1,g.health)
        self.assertEqual(g.monster_hits,1)
        self.assertGreater(q.guardian.afterglow,0)
        g.toggle_protection()
        for _ in range(150):tick_flight(g,.05,(0,0))
        self.assertEqual(hp-1,g.health)
        self.assertEqual(g.monster_hits,1)
        self.assertGreater(q.guardian.afterglow,0)
        self.assertEqual(q.guardian.shields,2)

    def test_avoid_and_interrupt(self):
        g,q=self.g,self.q
        g.interact()
        hp=g.health
        for _ in range(106):g.tick(.05)
        origin=q.guardian.mark
        g.position=center(self.route[self.route.index(q.stations[2])-2])
        self.assertFalse(occluded(g._maze,g.position,q.target))
        for _ in range(45):g.tick(.05)
        self.assertEqual(q.guardian.blast,origin)
        self.assertEqual(g.health,hp)
        g.position=origin
        for _ in range(124):g.tick(.05)
        shoot(g)
        self.assertIsNotNone(q.guardian.mark)
        g.hand_attack()
        self.assertIsNone(q.guardian.mark)
        for _ in range(35):g.tick(.05)
        self.assertEqual(g.health,hp)
        g.interact()
        g.interact()
        self.assertEqual(q.guardian.shields,1)
        self.assertNotIn(-1,q.locks)

    def test_stale_scan_cannot_lock_second_shield(self):
        g,q=self.g,self.q
        g.interact()
        shoot(g)
        while g.scan_cooldown:g.tick(.05)
        opts,job=g.begin(self.a.sample_source())
        g.hand_attack()
        g.publish(job(),opts)
        self.assertEqual(q.guardian.shields,1)
        self.assertNotIn(-1,q.locks)
    def test_live_hints(self):
        g,q=self.g,self.q
        self.place(0)
        self.assertTrue(g.interact())
        self.assertIn('Space',next_step(self.a))
        shoot(g)
        self.assertIn('collect',next_step(self.a))
        q.opened=False
        q.leave(g)
        self.place(1)
        self.assertTrue(g.interact())
        shoot(g)
        self.assertIn('Move',next_step(self.a))
        from echobat.aurora import second_spot
        g.position=second_spot(g)
        self.assertIn('second',next_step(self.a))
        shoot(g)
        self.assertTrue(q.opened)


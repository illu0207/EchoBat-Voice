import unittest
from math import dist
from types import SimpleNamespace as Obj
from night_dive import NightDive,pg
from echobat.monsters import center,occluded
from echobat.maze import shortest_route
from verify_route import shoot
from echobat.ember import EmberGame,amount,inside

class Play(unittest.TestCase):
    def setUp(self):
        a=self.a=NightDive(check=True,sound=False)
        a.start(True)
        self.g=g=a.game
        self.assertIsInstance(g,EmberGame)
        self.q=q=g.quest
        self.route=r=shortest_route(g._maze)
        g.position=center(r[r.index(q.stations[0])-1])
        self.assertTrue(inside(g))

    def tearDown(self):
        self.a.team.close()
        self.a.executor.shutdown()
        pg.quit()

    def test_charge(self):
        g,q=self.g,self.q
        self.assertEqual([amount(x) for x in [.13,.19,.7]],[100,50,25])
        g.monsters=[]
        self.assertTrue(g.interact())
        shoot(g)
        sc=g.last_scan
        q.charge=0;q.opened=False
        class Trial:
            strategy=Obj(resolution=.57)
            def __getattr__(self,k):return getattr(sc,k)
            def beams(self,f):return self.valid
        trial=Trial()
        for count in range(1,5):
            trial.valid=[]
            q.observe(g,trial,True,[])
            self.assertEqual(q.charge,(count-1)*25)
            trial.valid=[Obj(first=Obj(confidence=.6))]
            q.observe(g,trial,True,[])
            self.assertEqual(q.charge,count*25)
        for _ in range(60):g.tick(.05)
        self.assertEqual(g.collected,1)
        self.assertEqual(q.progress,1)
        self.assertEqual(g.energy,g.max_energy)

    def test_blocked(self):
        g,q=self.g,self.q
        from echobat.game import collides
        cells=((y,x) for y in range(g.size) for x in range(g.size))
        g.position=next(center(c) for c in cells if not collides(g._maze,*center(c)) and dist(center(c),q.target)<1.8 and occluded(g._maze,center(c),q.target))
        shoot(g)
        self.assertEqual(q.charge,0)

    def test_plain_and_locked(self):
        g,q=self.g,self.q
        m,n=g.monsters[:2]
        m.position=g.position
        n.position=center(next(c for c in self.route if dist(center(c),g.position)>2.6))
        self.assertEqual(g.hand_attack(),1)
        self.assertEqual(m.hp,1)
        self.assertGreater(m.stunned,0)
        self.assertFalse(g.hand_attack())
        g.attack_wait=0;g.energy=20
        q.locks[1]=(n.position,4.)
        self.assertEqual(g.hand_attack(),1)
        self.assertEqual(g.energy,35)
        self.assertEqual(q.locks[0][0],n.position)
        n.position=g.position
        g.attack_wait=0
        self.assertEqual(g.hand_attack(),1)
        self.assertFalse(g.monsters)
        self.assertEqual(g.kills,2)
        for _ in range(120):g.tick(.05)
        self.assertFalse(g.monsters)
        self.assertIsNone(g.nearest_audio())
        g.status='victory'
        total=g.report()[2]
        g.kills=0
        self.assertEqual(total-g.report()[2],200)

    def test_pending(self):
        g,q=self.g,self.q
        m,n=g.monsters[:2]
        m.position=g.position
        n.position=center(next(c for c in self.route if dist(center(c),g.position)>2.6))
        q.locks[0]=(m.position,4.)
        opts,work=g.begin(self.a.sample_source())
        g.hand_attack()
        self.assertEqual(g.target_snapshot,[n.position])
        g.publish(work(),opts)
        self.assertNotIn(0,q.locks)
        self.assertEqual(g.monsters,[n])
        self.a.draw()


"""Independent, fully enumerated projection check for the two-world evidence test."""
from itertools import product

import numpy as np

from certificates import ambiguity
from verify import matchings,maxima


def main():
    rng=np.random.default_rng(4701)
    catalogue=matchings(1,2)
    q=7
    total=0
    stats={True:0,False:0}
    for _ in range(90):
        x=[(int(k),int(k+d)) for k,d in zip(rng.integers(-2,3,3),rng.integers(0,3,3))][:1]
        # Use a small integer grid with a denominator valid for both copies.
        y=[(int(k),int(k+d)) for k,d in zip(rng.integers(-2,3,2),rng.integers(0,3,2))]
        a,b=sorted(map(int,rng.integers(-3,4,2)))
        for shared in ([],[0],[1,2],[0,1,2]):
            evidence=[set(),set()]
            for t in product(*(range(q*l,q*h+1) for l,h in [*x,*y])):
                g={(0,j) for j in range(2) if q*a<=t[0]-t[j+1]<=q*b}
                for m in maxima(g,catalogue):
                    evidence[(0,0) in m].add(tuple(t[v] for v in shared))
            expected=bool(evidence[0]&evidence[1])
            received,_,_=ambiguity(x,y,a,b,(0,0),shared)
            assert received == expected
            stats[received]+=1
            total+=1
    print(total,"two-world evidence checks passed:",stats)


if __name__=="__main__":
    main()

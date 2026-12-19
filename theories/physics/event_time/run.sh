#!/bin/bash
# independent escape in event time: M L W/kT, at most 3 jobs at once
while read M L W; do ./event $M $L $W 100000000 0 > ev_${M}_${L}_$W.txt 2> ev_${M}_${L}_$W.log &
while [ $(jobs -r | wc -l) -ge 3 ]; do sleep .2; done; done <<X
1000 1 14
1000 2 14
1000 10 14
1000 10 2
1000 10 30
100 10 14
100 10 30
X
wait

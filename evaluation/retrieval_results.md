
Chunk size 1000 / overlap 200  [current setting]  (20 chunks)
   K   Hit@K   Precision@K   Recall@K   MRR@K
   1   0.968       0.968      0.948   0.968
   3   0.992       0.347      0.992   0.979
   4   0.992       0.260      0.992   0.979
   5   1.000       0.210      1.000   0.980

Score ranges (cosine similarity)
  best relevant chunk, answerable questions : median 0.708, lowest 0.000
  top chunk, unanswerable questions     : median 0.677, highest 0.704
  top chunk, irrelevant   questions     : median 0.558, highest 0.564

Threshold sweep
  threshold   answerable kept   unanswerable rejected   irrelevant rejected
     0.50          99.2%               0.0%                   0.0%
     0.55          99.2%               0.0%                  25.0%
     0.60          99.2%               0.0%                 100.0%
     0.65          92.8%              37.5%                 100.0%
     0.70          58.4%              87.5%                 100.0%
     0.75           7.2%             100.0%                 100.0%

Questions with no relevant chunk in the top 4: 1 of 125
  A004  gold page [1]  retrieved pages [12, 10, 18, 9]  |  Where can employees send policy questions?

Chunk size 500 / overlap 100  (33 chunks)
   K   Hit@K   Precision@K   Recall@K   MRR@K
   1   0.928       0.928      0.908   0.928
   3   0.992       0.371      0.992   0.957
   4   0.992       0.278      0.992   0.957
   5   0.992       0.222      0.992   0.957

Chunk size 300 / overlap 60  (49 chunks)
   K   Hit@K   Precision@K   Recall@K   MRR@K
   1   0.968       0.968      0.944   0.968
   3   1.000       0.368      0.996   0.984
   4   1.000       0.278      1.000   0.984
   5   1.000       0.222      1.000   0.984
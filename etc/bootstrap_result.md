Bootstrap result of 1,000 iterations

| Comparison | difference | boot 2.5th | boot 97.5th | SE_boot | SE_seed | SE_total | z | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CTR: MMoE − SingleTaskMLP | -0.000071 | -0.000253 | 0.000121 | 0.00009540816327 | 0.00144927023 | 0.001452407284 | -0.05 | no difference |
| CTR: PLE − SingleTaskMLP | 0.000261 | 0.000113 | 0.000424 | 0.00007933673469 | 0.001919442627 | 0.001921081549 | 0.14 | no difference |
| CTCVR: MMoE − SingleTaskMLP | 0.0036 | 0.001221 | 0.006269 | 0.001287755102 | 0.003670289498 | 0.003889644997 | 0.93 | not significant |
| CTCVR: PLE − SingleTaskMLP | 0.004671 | 0.002138 | 0.007564 | 0.001384183673 | 0.003180570263 | 0.003468716137 | 1.35 | not significant |
| CTR: MMoE − SharedBottom | 0.001991 | 0.001844 | 0.002142 | 0.00007602040816 | 0.00112650628 | 0.001129068422 | 1.76 | not significant |
| CTR: PLE − SharedBottom | 0.002323 | 0.002162 | 0.002496 | 0.00008520408163 | 0.00168905068 | 0.001691198373 | 1.37 | not significant |
| CTCVR: MMoE − SharedBottom | 0.005037 | 0.002815 | 0.007490 | 0.001192602041 | 0.00478471067 | 0.004931100874 | 1.02 | not significant |
| CTCVR: PLE − SharedBottom | 0.006108 | 0.004158 | 0.007998 | 0.0009795918367 | 0.004420232845 | 0.004527478169 | 1.35 | not significant |
| **CVR: ESMM − SingleTaskMLP** | 0.015808 | 0.011642 | 0.020382 | 0.002229591837 | 0.001322135016 | 0.002592126686 | **6.10** | **significant** |
| **CTR x CVR: ESMM − SingleTaskMLP** | 0.00731 | 0.005025 | 0.009651 | 0.001180102041 | 0.003112758841 | 0.003328950049 | **2.20** | **borderline** |

Columns
- difference: Difference between each model's averaged AUC for 5-seed runs
- boot 97.5th: 97.5th difference of bootstrap with 1,000 iterations
- boot 2.5th: 2.5th difference of bootstrap with 1,000 iterations
- SE_boot `= (97.5th - 2.5th) / 3.92`: Standard error for bootstrap. 3.92 comes from 95% interval of normal distribution.
- SE_seed `= sqrt((SD_A^2 + SD_B^2)/5)`: Standard error for 5-seed runs. Using each model's per-seed SD(standard deviation) with ddof=1
- SE_total `= sqrt(SE_boot^2 + SE_seed^2)`
- z `= difference / SE_total`

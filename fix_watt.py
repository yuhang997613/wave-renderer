#!/usr/bin/env python3
t = open('cru_watt.v').read()
old = 'reg [15:0] amp = (qk_re[i][j] > qk_im[i][j]) ? qk_re[i][j] : qk_im[i][j];\n                        attn[i][j] <= amp;'
new = 'attn[i][j] <= (qk_re[i][j] > qk_im[i][j]) ? qk_re[i][j] : qk_im[i][j];'
t = t.replace(old, new)
open('cru_watt.v', 'w').write(t)
print('FIXED')

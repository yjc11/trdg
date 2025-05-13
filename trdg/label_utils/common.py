# -*- coding: utf-8 -*-
# ================================================================
#   God Bless You.
#
#   file name: common.py
#   author: klaus
#   email: klaus.cheng@qq.com
#   created date: 2019/05/05
#   description:
#
# ================================================================

import numpy as np


def truncx(x, min_val, max_val):
    if x < min_val:
        return min_val
    elif x > max_val:
        return max_val
    else:
        return x


def list_to_np(a):
    """
    convert list in a to numpy
    """
    if type(a) is not dict:
        return

    for k, v in a.items():
        # the types must match, too
        if type(v) is list:
            a[k] = np.array(v)

        # recursively dicts
        if type(v) is dict:
            try:
                list_to_np(v)
            except:
                print(('Error under config key: {}'.format(k)))
                raise

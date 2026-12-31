# Report the quotient of the medians beside the median of the paired ratios.
# Input lines are: side round key median_ns
# side is new or ref. A ratio below 1 means the new side is faster.
function median(arr, n,    i, j, key, tmp) {
    for (i = 1; i <= n; i++) tmp[i] = arr[i]
    for (i = 2; i <= n; i++) {
        key = tmp[i]
        j = i - 1
        while (j >= 1 && tmp[j] > key) {
            tmp[j + 1] = tmp[j]
            j--
        }
        tmp[j + 1] = key
    }
    if (n % 2 == 1) return tmp[(n + 1) / 2]
    return (tmp[n / 2] + tmp[n / 2 + 1]) / 2
}
{
    side = $1
    round = $2
    key = $3
    val = $4 + 0
    if (!(key in seen)) {
        seen[key] = 1
        order[++nkeys] = key
    }
    value[side, key, round] = val
    have[side, key, round] = 1
    if (round + 0 > top) top = round + 0
}
END {
    for (k = 1; k <= nkeys; k++) {
        key = order[k]
        n = 0
        for (r = 0; r <= top; r++) {
            if (((("new") SUBSEP key SUBSEP r) in have) && ((("ref") SUBSEP key SUBSEP r) in have)) {
                n++
                a[n] = value["new", key, r]
                b[n] = value["ref", key, r]
                q[n] = a[n] / b[n]
            }
        }
        if (n == 0) continue
        ma = median(a, n)
        mb = median(b, n)
        mq = median(q, n)
        printf "%s rounds %d new_median_ns %.3f ref_median_ns %.3f quotient_of_medians %.3f median_of_paired_ratios %.3f\n",
            key, n, ma, mb, ma / mb, mq
    }
}

$ErrorActionPreference = 'Stop'

$url = 'https://raw.githubusercontent.com/mahmmooudian/Med-AGCNet/a1f84840136ac96bfc98ee8f76748a579dc78c25/README.md'

$client = New-Object System.Net.WebClient
$client.Encoding = [System.Text.Encoding]::UTF8

try {
    $readme = $client.DownloadString($url)
}
finally {
    $client.Dispose()
}

$readme = $readme.Replace("`r`n", "`n")

$equations = @'
X ∈ ℝ^(B × C × H × W)
F_l = GELU(BN(DWConv_(3 × 3)(X)))
F_r = GELU(BN(DWConv_(k × k)(X)))
k ∈ {7, 9}
s_i = W_a × x_i + b_a
a_i = exp(s_i) / (Σ[j=1..HW] exp(s_j))
z = Σ[i=1..HW] (a_i × x_i)
d_g = max(floor(C / 8), 16)
w_g = σ(W_2 × GELU(LN(W_1 × z + b_1)) + b_2)
F_g = X ⊙ w_g
q_c = (1 / (H × W)) × Σ[i=1..H] Σ[j=1..W] X[c,i,j]
d_f = max(floor(C / 4), 16)
g = σ(W_f2 × GELU(W_f1 × q + b_f1) + b_f2)
g = [g_l, g_r, g_g]
F_fused = g_l ⊙ F_l + g_r ⊙ F_r + g_g ⊙ F_g
g_l[c] + g_r[c] + g_g[c] ≠ 1  (in general)
F_fixed = (1 / n) × Σ[j=1..n] F_j
P = GELU(BN(Conv_(1 × 1)(F_fused)))
Y = BN(X + P)
h_c = (1 / (H × W)) × Σ[i=1..H] Σ[j=1..W] F[c,i,j]
z = W_c × Dropout(LN(h)) + b_c
p_k = exp(z_k) / (Σ[j=1..K] exp(z_j))
P_standard = k² × C × M
O(H × W × k² × C × M)
P_depthwise = k² × C
O(H × W × k² × C)
P_pointwise = C²
O(H × W × C²)
O(H × W × C)
O(n × H × W × C)
X'[c,i,j] = (X[c,i,j] − μ_c) / σ_c
w_c = N / (K × n_c)
ℓ_i = −w[y_i] × log(p[i,y_i])
L = −Σ[i=1..B] (w[y_i] × log(p[i,y_i]))~~NL~~    / Σ[i=1..B] w[y_i]
L = −(1 / B) × Σ[i=1..B] log(p[i,y_i])
a_i = 1 / n[y_i]
P(i) = a_i / (Σ[j=1..N] a_j)
m_t = β_1 × m[t−1] + (1 − β_1) × g_t
v_t = β_2 × v[t−1] + (1 − β_2) × g_t²
m̂_t = m_t / (1 − β_1^t)
v̂_t = v_t / (1 − β_2^t)
θ_t = (1 − η_t × λ) × θ[t−1]~~NL~~      − η_t × m̂_t / (√(v̂_t) + ε)
η_t = η_min + 0.5 × (η_max − η_min) × (1 + cos(π × t / T))
g' = g × min(1, G / ||g||₂)
S_t > S_best + δ
δ = 0
T = {0.05 + 0.005 × j | j = 0, 1, ..., 180}
ŷ(τ) = 1  if p ≥ τ~~NL~~       0  if p < τ
τ* = argmax over τ ∈ T of M(y_val, ŷ_val(τ))
ŷ = argmax over k of p_k
Accuracy = (1 / N) × Σ[i=1..N] indicator(ŷ_i = y_i)
Accuracy = (TP + TN) / (TP + TN + FP + FN)
BalancedAccuracy = (1 / K) × Σ[k=1..K] Recall_k
BalancedAccuracy = (Sensitivity + Specificity) / 2
Precision = TP / (TP + FP)
Recall = TP / (TP + FN)
Sensitivity = TP / (TP + FN)
Specificity = TN / (TN + FP)
F1 = (2 × Precision × Recall) / (Precision + Recall)
F1_macro = (1 / K) × Σ[k=1..K] F1_k
F1_weighted = Σ[k=1..K] ((n_k / N) × F1_k)
MCC = (TP × TN − FP × FN)~~NL~~      / √((TP + FP) × (TP + FN) × (TN + FP) × (TN + FN))
FPR = FP / (FP + TN)
AUC_ROC = ∫[0..1] TPR(FPR) dFPR
AP = Σ[n] ((R_n − R[n−1]) × P_n)
CM = [ TN  FP ]~~NL~~     [ FN  TP ]
A^k ∈ ℝ^(H × W)
α_k^c = (1 / (H × W)) × Σ[i=1..H] Σ[j=1..W]~~NL~~        (∂y^c / ∂A^k[i,j])
L_GradCAM^c = ReLU(Σ[k] (α_k^c × A^k))
L' = (L − min(L)) / (max(L) − min(L) + ε)
ε = 10^(−8)
I_overlay = (1 − α) × I + α × H
α = 0.45
'@

$equations = $equations -split '\r?\n'

$matches = [regex]::Matches(
    $readme,
    '(?ms)^```math\n.*?^```$'
)

if ($matches.Count -ne 73 -or $equations.Count -ne 73) {
    throw 'Equation count validation failed.'
}

for ($i = $matches.Count - 1; $i -ge 0; $i--) {
    $match = $matches[$i]

    $equation = $equations[$i].Replace('~~NL~~', "`n")

    $replacement = '```text' + "`n" + $equation + "`n" + '```'

    $readme = $readme.Remove(
        $match.Index,
        $match.Length
    ).Insert(
        $match.Index,
        $replacement
    )
}

$note = @'
**Equation notation:** Mathematical expressions in this document use
portable plain-text notation so they remain readable in GitHub preview
and other Markdown viewers. `Σ[i=a..b]` denotes a sum over the stated
index range, `⊙` denotes element-wise multiplication, and bracketed
indices identify tensor elements.
'@

$note = $note.Replace("`r`n", "`n")

$heading = "## Neural Network Architecture`n`n"

$readme = $readme.Replace(
    $heading,
    $heading + $note + "`n`n"
)

$hash = [BitConverter]::ToString(
    [System.Security.Cryptography.SHA256]::Create().ComputeHash(
        [System.Text.Encoding]::UTF8.GetBytes($readme)
    )
).Replace('-', '').ToLowerInvariant()

$expectedHash = 'e45384d153fe492d7a233e536f83ee1be927990b70467a33731bb574c85d9350'

if ($hash -ne $expectedHash) {
    throw 'README integrity verification failed.'
}

Set-Clipboard -Value $readme

Write-Host ''
Write-Host 'README copied successfully!' -ForegroundColor Green
Write-Host '73 equations preserved.' -ForegroundColor Green
Write-Host '26 Mermaid diagrams preserved.' -ForegroundColor Green
Write-Host 'Integrity verification: PASSED' -ForegroundColor Green
Write-Host 'Paste the complete README into GitHub using Ctrl+V.'

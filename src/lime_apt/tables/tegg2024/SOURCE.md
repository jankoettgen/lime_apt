# F(CSR)_parameters.csv

Coefficients a and b of the field as a function of the charge state ratio,

    F = a * (1 - b / (CSR**0.3 + b + 0.256))   [V/nm]   (equation 14),

for each element and pair of charge states, valid for 1e-4 <= CSR <= 1e4.

**Source.** Supplementary data of L. Tegg, L. T. Stephenson, J. M. Cairney, "Estimation of the
Electric Field in Atom Probe Tomography Experiments Using Charge State Ratios", Microscopy and
Microanalysis 30 (2024) 466-475, doi:10.1093/mam/ozae047 (preprint arXiv:2402.04608). The file is
`F(CSR)_parameters.csv` from `ozae047_supplementary_data.zip`, copied byte for byte, not retyped:
SHA-256 `974baffaac838b68254c7d7611398dbd8223d78f899e1b9272f4faf557028071`.

**License.** The article is open access under the Creative Commons Attribution 4.0 International
license (CC BY 4.0, https://creativecommons.org/licenses/by/4.0/), as stated on its first page:
"© The Author(s) 2024. Published by Oxford University Press on behalf of the Microscopy Society of
America." The supplementary archive carries no license statement of its own; it is distributed with
the article and used here under the article's license, with the attribution above. No changes were
made to the file.

**Columns.** Atomic number, element name, CSR as a string (e.g. `++/+`), the lower charge state n,
a (V/nm), b. One element name is not a plain symbol: `C (graphite)`; LIME reads it as carbon
(`lime_apt.io.field_coefficients`).

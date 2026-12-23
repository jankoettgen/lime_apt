# isotopic_compositions.txt

Relative atomic masses and isotopic compositions of all elements, as published by NIST.

**Source.** "Atomic Weights and Isotopic Compositions for All Elements", NIST Physical Measurement
Laboratory, https://physics.nist.gov/cgi-bin/Compositions/stand_alone.pl?ele=&ascii=ascii2&isotype=some
(linearized ASCII output, "most common isotopes"), retrieved 2026-10-07. Column descriptions:
https://www.nist.gov/pml/atomic-weights-and-isotopic-compositions-column-descriptions

**What was taken.** The records inside the page's `<pre>` block, byte for byte: from the first
`Atomic Number = 1` up to the end of the last record (354 records). Left out are only the HTML
link above the records and the HTML navigation line below them. Empty fields appear in the source
as an HTML non-breaking space (`&nbsp;`) or nothing; both were kept as they are and are read as
empty. SHA-256 of the downloaded page: `aa069c0933a6aa9935a4843ba6789891a8d248adc3aec4d3c531ed72ccb7034c`;
of this file: `5cd107dc475079ace81f0f378ddee8a05b9d5b5c717b39fe92edecc95f62bf28`.

**Use.** Data published by NIST, an agency of the U.S. government, with this page as source.
LIME (`lime_apt.io.isotopes`) uses the relative atomic mass and the isotopic composition (natural
abundance); an isotope counts as naturally occurring when its isotopic composition is given and
greater than zero. Hydrogen's isotopes appear as `D` and `T` in the source and are read as H.

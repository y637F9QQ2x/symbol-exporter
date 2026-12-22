# Symbol Exporter

Symbol Exporter writes what you learned about a binary in Binary Ninja (function
and data names, types, prototypes and the binary's sections) into files that
debuggers and other tools can load:

* an **ELF symbol file** with a symbol table and DWARF 4 debug information,
* an **MSVC-style linker map** (`link.exe /MAP` layout), numbered by the
  binary's own sections,
* **GDB and LLDB scripts** that load the ELF symbol file for a module at a
  given runtime address.

Everything that parses or produces these formats lives in a pure-Python core
(`symbol_exporter/core`, standard library only) that has its own readers, so
every output is re-parsed and compared in the test suite.

Binary Ninja's own DWARF Export and other tools that inspired this one are
credited under [Prior art](#prior-art).

## Installation

- **Extension Manager:** `Plugins > Manage Extensions`, search for
  `Symbol Exporter` and install it (once it is listed there).
- **Manually:** clone this repository into the Binary Ninja user plugin
  folder (`Plugins > Open Plugin Folder...`) and restart Binary Ninja:

  ```
  git clone https://github.com/y637F9QQ2x/symbol-exporter
  ```

Requires Binary Ninja build 10601 or newer with Python 3. There are no Python
dependencies outside the standard library.

## Quick start: debugging with GDB or LLDB

1. Start or attach to the process in the debugger and find the module's base
   address: `info proc mappings` or `info sharedlibrary` in GDB, `image list`
   in LLDB (`lm` in WinDbg shows the same value).
2. In Binary Ninja, run **Plugins > Symbol Exporter > Export GDB/LLDB Bundle...**,
   pick a folder and enter that base address (leave it empty when the module
   is loaded at the image base Binary Ninja shows).
3. Load the symbols:
   * GDB: `source /path/to/<binary>.gdb`
   * LLDB: `command source /path/to/<binary>.lldb`
4. The verification lookups at the end of the script (`info symbol ...`,
   `image lookup --address ...`) should name exported symbols.  They check
   one symbol in each of the binary's sections first and then functions;
   the loader's header symbols at the image base come last.

When ASLR loads the module somewhere else next time, edit one line instead of
exporting again: the `set $sym_base = 0x...` line of the GDB script (every
address in it is computed from `$sym_base`), or the `--slide` value of the
LLDB script.

WinDbg and x64dbg are not targeted (they read PDB files); tools that read
MSVC linker maps can use the map.

## Commands

All commands are in the **Plugins > Symbol Exporter** menu and run in a
background task that shows its progress and can be cancelled from the task
list.  When analysis is still running, the command first asks whether to wait
for it to finish (so that functions found later are not missing), export what
is known now, or cancel.  While the task waits for analysis it checks four
times a second whether it was cancelled, so cancelling it stops the wait (the
analysis itself keeps running) and writes nothing.  The result is shown in a report (files, counts,
skipped entries, how to load the files); failures and empty results are shown
in a message box and written to the log.

| Command | Prompts | Output |
| --- | --- | --- |
| Plugins > Symbol Exporter > Export ELF Symbol File... | file name | ELF symbol file (with DWARF unless disabled) |
| Plugins > Symbol Exporter > Export Linker Map... | file name | MSVC-style linker map |
| Plugins > Symbol Exporter > Export GDB/LLDB Bundle... | folder, runtime base address | `<binary>.sym.elf`, `<binary>.map`, `<binary>.gdb`, `<binary>.lldb` |

The runtime base prompt takes a hexadecimal address (`0x` prefix optional,
WinDbg-style `` ` `` separators allowed); an empty answer uses the view's image
base.  If any of the four bundle files already exists, the command lists them
and asks before replacing them (scripts you edited are not overwritten
silently).

Nothing is written when nothing qualifies for export: the message explains
why (for example that every function only has a name Binary Ninja generated
and *Export Generated Names* is off) and which setting changes it.  All files
are generated in memory first and written through temporary files; the bundle
replaces either all four files or none of them.

## What is exported

* **Functions** from `bv.functions`: the name, the size of the contiguous run
  of address ranges at the entry point, the prototype (parameter names and
  types, `...`, the return type, *no return*) and, for functions split into
  several chunks, every range.  Detached chunks also get a local
  `<name>.cold.<n>` symbol.
* **Function aliases**: other function symbols at the same address (symbol
  table only), and function symbols Binary Ninja did not analyse into
  functions (size 0).
* **Import stubs and slots** inside the module (optional, on by default): PLT
  entries and import thunks as `name@plt` functions, import address table and
  GOT slots as `__imp_name` objects.  External symbols, which live in other
  modules, are never exported.
* **Data symbols** (`DataSymbol`) with the size and type of the data variable
  at that address.  Data whose type cannot be represented is described as
  `unsigned char[size]`.
* **Local labels** (optional, off by default) as `STT_NOTYPE` symbols.
* **Bindings**: Binary Ninja's local, global and weak bindings become
  `STB_LOCAL`, `STB_GLOBAL` and `STB_WEAK`.
* **Names**: raw Itanium (`_Z...`) and Rust mangled names by default, which GDB
  and LLDB demangle themselves; MSVC-mangled names (`?foo@@...`), which GDB
  cannot demangle, are always exported demangled; optionally every name is
  exported demangled.  DWARF always records the unqualified name, the
  enclosing namespaces and the mangled linkage name.  Names are made valid
  (NUL removed, invalid Unicode replaced, at most 16384 UTF-8 bytes), and
  control characters and bidirectional-text controls become `?`, so a name
  from the binary cannot send terminal escape sequences through a debugger's
  output.
* **Types** (DWARF): integers, `char` variants, booleans, floats, wide
  characters, pointers, `const`/`volatile`, typedefs, structures, unions and
  classes (members, bit-fields, base classes), enumerations (enumerators and
  underlying type), arrays and function types, including recursive types such
  as `struct node { struct node *next; }`.  A reference to a structure that is
  not defined becomes a declaration.  C++ references are exported as pointers;
  a pointer whose width differs from the address size gets its own name
  (`void* __ptr32` in a 64-bit view).
* **ARM**: Thumb functions get bit 0 set in their ELF symbol value, as the ARM
  ELF ABI specifies, and `$a`/`$t` mapping symbols mark ARM and Thumb code
  (also where an instruction-set switch happens inside a function); `$d` marks
  data inside code sections (literal pools).  AArch64 gets `$x`/`$d`.
  Functions at odd addresses on ARM targets cannot be represented and are
  skipped.

**Generated names.** With *Export Generated Names* off, names that Binary
Ninja made up are left out: the default names of functions without a symbol
(`sub_401000`), automatic symbols with a default name, and the data symbols
Binary Ninja's loaders create for the file's own headers (`__elf_header`,
`__elf_program_headers`, `__dos_header`, `__pe64_optional_header`,
`__section_headers`, `__macho_header`, ...).  Names from the binary's own symbol
tables and names you set are always exported, even a name you set to
`sub_1234`.

Entries that cannot be represented (no usable name, below the lowest mapped
address, an address range past the end of the address space, an odd ARM
function address) are skipped; the report and the log list the first of them
with the reason.  Details beyond the format limits are left out instead of the
function: a function with more than 4096 chunks keeps only the size of its
entry chunk, one with more than 1024 parameters gets no prototype, and a name
nested more than 64 scopes deep keeps its symbol name without the scopes.
Types nested more than 64 levels deep, or needing more than 200000 conversion
steps, are cut short, and no more than 65536 types are described.  None of
these cuts is silent: after an ELF symbol file or bundle export, the report
lists each kind under "Described incompletely" with its count (for type cuts,
a lower bound), and the log repeats it as a warning.

## Output formats

### ELF symbol file

An `ET_EXEC` ELF file (32- or 64-bit, matching the architecture) without
program headers.

* **Sections**: one `SHT_NOBITS` placeholder for each of the binary's sections
  (`bv.sections`, or its segments for raw and firmware views), with flags from
  the section semantics: code `SHF_ALLOC|SHF_EXECINSTR`, read-only data
  `SHF_ALLOC`, writable data `SHF_ALLOC|SHF_WRITE`.  Symbols outside every
  section (for example the loader's header symbols at the image base) get
  synthetic sections that only fill the gaps.  No two allocated sections
  overlap, and every symbol's `st_shndx` is the section that contains it, so
  GDB classifies and relocates every symbol with its section.  The
  thread-local `.tbss` template takes no address space and overlaps the
  sections after it (typically `.init_array` and `.fini_array`); it, and any
  section that extends past its segment, gives way to the other sections: it
  keeps only the uncovered part that begins at its own start, and is left out
  when another section covers its start (symbols in any hole further on get a
  synthetic section instead).
* **Addresses** are the module's link-time addresses (the original image base,
  also when the view was rebased in Binary Ninja), which is what debuggers
  expect when they relocate a symbol file together with its module.
* `.note.gnu.build-id`: the analysed binary's identity, so debuggers can match
  the file to the module: the ELF `NT_GNU_BUILD_ID`, the PE CodeView (`RSDS`)
  GUID plus age, or the Mach-O `LC_UUID`.  LLDB derives the same UUID from it
  as from the module itself.
* The `e_machine`, `e_flags` and OS ABI are copied from the analysed binary
  when it is an ELF file, so ABI details (RISC-V float ABI, MIPS ABI) match;
  otherwise they come from the architecture table below.
* `.debug_abbrev`, `.debug_info`, `.debug_str`, `.debug_ranges` (DWARF).
* `.symtab` (local symbols first, then global and weak ones), `.strtab`,
  `.shstrtab`.

Output is deterministic: the same names and types produce identical bytes in
any input order.

### DWARF

One DWARF 4 compile unit named after the binary, with `DW_AT_comp_dir` when the
file's directory is known, and a language detected from the mangled names (C++
for Itanium/MSVC names, Rust for Rust names, C99 otherwise).  Names are shared
through `.debug_str`; the abbreviation table is generated from the entries
used.  The unit uses the 32-bit DWARF format and switches to the 64-bit format
when the information would not fit.

* `DW_TAG_subprogram`: `DW_AT_name`, `DW_AT_linkage_name`, `DW_AT_external`
  (not for local symbols), `DW_AT_prototyped`, `DW_AT_noreturn`,
  `DW_AT_low_pc`/`DW_AT_high_pc`, or `DW_AT_ranges` and `DW_AT_entry_pc` for
  split functions (the entry chunk listed first: GDB takes the start of the
  first range as the entry of a non-contiguous function), the return type, and `DW_TAG_formal_parameter`/
  `DW_TAG_unspecified_parameters` children.
* `DW_TAG_variable` with a `DW_OP_addr` location for every typed data object.
* Scopes as compilers emit them: `DW_TAG_namespace` entries built from the
  qualified symbol and type names, with types declared inside them under
  their unqualified name (`class ns::Cls` is `DW_TAG_class_type Cls` in
  `DW_TAG_namespace ns`, a type `ns::Cls::Inner` is nested in that class).
  When a scope of a symbol is a known structure, union or class, the scope
  is that type's own entry: methods (`DW_TAG_subprogram`) and static data
  members (`DW_TAG_member`) are declared in it with `DW_AT_declaration`, and
  defined at the unit level with `DW_AT_specification` (address, ranges,
  location); a first parameter `this` that points to the class is marked
  `DW_AT_artificial`, so debuggers treat the method as non-static.  So
  `image lookup -t ns::Cls`, `expr sizeof(ns::Cls)`, `b ns::Cls::method` and
  `target variable ns::Cls::count` work in LLDB.  A scope below a class that
  is not a known type becomes an incomplete structure declaration (only
  classes can be nested in classes); a scope without a known type at all is
  a namespace, since nothing tells a class scope from a namespace then.
* Types as listed above; anonymous pointer, `const`, array and function types
  carry no name, as compilers emit them.

There is no line-number or local-variable information, and parameters have no
location (Binary Ninja knows where a parameter is at the entry point only; a
location for the whole function would show wrong values once the register is
reused).

### Linker map

The MSVC `link.exe /MAP` layout: module name, preferred load address (the
link-time image base), a section table built from the binary's own sections in
address order (for a PE file, its section table) with their real starts,
lengths and `CODE`/`DATA` class, "Publics by Value" with `section:offset`
relative to the section that contains each symbol, the absolute address
(`Rva+Base`) and `f` for functions, the `entry point at` line, and local
symbols under "Static symbols".  Symbols outside every section (such as PE
header symbols) are listed in section `0000` with their absolute address.  The
format has no sizes or types.  Whitespace and non-printable characters in
names are replaced with `_` because the format is whitespace-delimited.
MSVC C++ names are listed demangled by default; with *Decorated MSVC Names in
Linker Maps* (`symbol_exporter.mapDecoratedNames`) on, functions and data
symbols with an MSVC-decorated name are listed under that name
(`?bar@Foo@@QEAAXH@Z`), as `link.exe /MAP` lists them.  Aliases and import
stubs keep their exported names.

### GDB and LLDB scripts

GDB:

```
set $sym_base = 0x555555554000
add-symbol-file "/path/target.sym.elf" $sym_base+0x1000 -s .rodata $sym_base+0x2000 -s .data $sym_base+0x3000
info symbol $sym_base+0x1000
```

The `.text` address is passed positionally, which every GDB version accepts
(8.2 and earlier require it); every other section gets a `-s` pair.  A comment
shows the single-offset form for GDB 8.3 and later (`add-symbol-file FILE -o
OFFSET`).  For an ELF module with a build-id, the script also says where to
copy the symbol file (`<dir>/.build-id/xx/yyyy.debug`) so that GDB loads it by
itself after `set debug-file-directory <dir>`.

LLDB, when the module is an ELF file with a build-id:

```
target symbols add "/path/target.sym.elf"
image lookup --address 0x555555555000
```

LLDB attaches the file to the loaded module with the same UUID and relocates
it with the module.  For every other module the script loads the file as a
separate module:

```
target modules add "/path/target.sym.elf"
target modules load --file "target.sym.elf" --slide 0x555555154000
```

That covers modules without a UUID, Mach-O modules (where LLDB looks for a
dSYM bundle rather than an ELF file) and PE modules.  LLDB does match the
symbol file to a PE module by its CodeView UUID with `target symbols add`,
but it then uses only the DWARF part of the file: anything that exists only
in the ELF symbol table (header and loader symbols, untyped data, `name@plt`
stubs, `__imp_` slots, aliases, `.cold` chunk labels, mapping symbols) stays
invisible, address lookups of data show no symbol, and a file exported
without DWARF does not match the module at all.  The separate module gives
LLDB the symbol table and the DWARF.

The slide is the module's runtime base minus its link-time base.  The
verification lookups (16 by default, at distinct addresses) use the runtime
base given at export: one in each of the binary's sections that holds a
symbol (code sections first, a function before data), then functions spread
over all of them, then data, aliases and stubs, and the symbols outside the
binary's sections (such as the loader's header symbols) last.

Scripts contain only fixed command words, hexadecimal addresses, the
`$sym_base` variable and the quoted symbol-file path, never symbol names, so
names from an analysed binary cannot inject debugger commands.  Paths
containing control, format or line separator characters are rejected, as are
backticks for LLDB (which evaluates them).  The bundle refers to the ELF by
absolute path; edit the scripts if you move the files to another machine.

### Loading an ELF symbol file by hand

*Export ELF Symbol File...* shows the exact commands after the export.  With the
module loaded at `BASE` and a link-time image base `LINK`:

* GDB 8.3 and later: `add-symbol-file FILE -o BASE-LINK`; older versions need
  `add-symbol-file FILE <.text address> -s <section> <address> ...` for every
  section (the report lists them).
* LLDB: `target symbols add FILE` for an ELF module with a build-id,
  otherwise (including PE modules, see above) `target modules add FILE` and
  `target modules load --file NAME --slide BASE-LINK`.
* Firmware: `gdb FILE` and `target remote ...` uses the file's addresses as
  they are.

## Supported architectures

| Binary Ninja architecture | ELF machine | Class / byte order | `e_flags` |
| --- | --- | --- | --- |
| `x86` | `EM_386` (3) | 32 / little | 0 |
| `x86_64` | `EM_X86_64` (62) | 64 / little | 0 |
| `armv7`, `thumb2` | `EM_ARM` (40) | 32 / little | `0x05000000` (EABI v5) |
| `armv7eb`, `thumb2eb` | `EM_ARM` (40) | 32 / big | `0x05800000` (EABI v5, BE8) |
| `aarch64` | `EM_AARCH64` (183) | 64 / little | 0 |
| `mips32`, `mipsel32` | `EM_MIPS` (8) | 32 / big, little | 0 |
| `mips64`, `mipsel64` | `EM_MIPS` (8) | 64 / big, little | 0 |
| `ppc`, `ppc_le` | `EM_PPC` (20) | 32 / big, little | 0 |
| `ppc64` | `EM_PPC64` (21) | 64 / big | 0 |
| `ppc64_le` | `EM_PPC64` (21) | 64 / little | 2 (ELFv2) |
| `rv32gc`, `rv64gc` | `EM_RISCV` (243) | 32, 64 / little | `0x5` (RVC, double-float ABI) |
| `msp430` | `EM_MSP430` (105) | 32 / little | 0 |

When the analysed binary is an ELF file, its own `e_machine`, `e_flags` and OS
ABI are used instead.  For RISC-V the float ABI and RVC flags otherwise follow
the ISA string in the architecture or platform name (`rv32imc` is soft-float,
`rv32imafc` single-float, `rv64gc` double-float).  Other architectures get a
machine number from the name's family (`x86*`, `arm*`/`thumb*`,
`aarch64*`/`arm64*`, `*mips*`, `ppc*`, `rv*`/`riscv*`, `msp430*`, `sh4`, `m68k`,
`xtensa`, `avr`, `tricore`, `nios2`, `sparc`, `loongarch`, `hexagon`, `arc`,
`s390`, `ia64`, `v850`, `m32r`, `mn10300`, `h8300`, `8051`, `rl78`, `rx`, `z80`,
`bpf`, `csky`) or `EM_NONE`, with the class and byte order taken from the
architecture.  MIPS ABI flags are only known from an ELF input file; otherwise
debuggers infer o32 for 32-bit and n64 for 64-bit files.

## Settings

| Setting | Title | Default | Effect |
| --- | --- | --- | --- |
| `symbol_exporter.includeDwarf` | Embed DWARF Debug Info | on | Add DWARF debug information to ELF symbol files |
| `symbol_exporter.includeDataSymbols` | Export Data Symbols | on | Export data symbols as well as functions |
| `symbol_exporter.includeAutoNames` | Export Generated Names | on | Export names Binary Ninja generated (see "Generated names") |
| `symbol_exporter.useRawNames` | Prefer Raw (Mangled) Names | on | Export raw Itanium/Rust mangled names (MSVC names are always demangled) |
| `symbol_exporter.includeImportStubs` | Export Import Stubs and Slots | on | Export import stubs (`name@plt`) and import slots (`__imp_name`) inside the module |
| `symbol_exporter.includeLocalLabels` | Export Local Labels | off | Export local code labels (without DWARF, GDB may then show labels in backtraces) |
| `symbol_exporter.mapDecoratedNames` | Decorated MSVC Names in Linker Maps | off | List MSVC C++ names in linker maps in their decorated form (`?bar@Foo@@...`), as `link.exe /MAP` does |
| `symbol_exporter.verifyLimit` | Script Verification Lookups | 16 | Number of verification lookups in the GDB/LLDB scripts (0-1000) |

The settings are under `Settings > Symbol Exporter`.  Earlier releases named
them `symbolExporter.<name>`; each setting lists its earlier key as an alias
(Binary Ninja's `aliases` setting property for deprecated keys), so values
saved under the earlier names are carried over to the new keys on upgrade.
With the settings core of Binary Ninja 6.0, a user setting saved under an
earlier key was checked to be read, and saved again, under the new key.

## Limitations

* The outputs are validated by this repository's own ELF, DWARF, map and
  script readers.  The test suite does not run GDB, LLDB, readelf or any other
  external tool.  LLDB 22 (the build that ships with Binary Ninja) was used by
  hand to confirm that it matches a symbol file to an ELF module by its
  build-id with `target symbols add`; that for a PE module (a symbol file
  built from `notepad.exe`'s sections and CodeView UUID) `target symbols add`
  uses only the DWARF, while the separate-module script with `--slide`
  resolves every symbol, including header symbols, untyped data, stubs and
  aliases, with and without DWARF; that it reads the types, prototypes,
  namespaces, bit-fields and split-function ranges (an address in a detached
  chunk resolves to its function, relative to the entry); that it finds
  namespaced types and class members by their qualified names (`image lookup
  -t ns::Cls`, `expr sizeof(ns::Cls)`, `b ns::Cls::method`, `target variable
  ns::Cls::count`); and that it parses the files for x86, ARM/Thumb in both
  byte orders, AArch64, MIPS, PowerPC 64 and RISC-V.  GDB was not available
  for such a check; the GDB scripts are checked by this repository's own
  script checker only.
* There is no line-number or local-variable information and parameters have no
  locations.
* A class scope is only recognised when Binary Ninja has a structure, union
  or class type with that qualified name; otherwise it is emitted as a
  namespace.  C++ references are exported as pointers, and member access
  (public/private) is not recorded.
* LLDB uses only the DWARF of a symbol file attached to a PE module with
  `target symbols add`, so the scripts load the file as a separate module for
  PE modules (see "GDB and LLDB scripts").
* The linker map does not record sizes or types.
* Generated scripts use absolute paths to the ELF symbol file.

## Prior art

Symbol Exporter is a modest, independent helper for one narrow workflow.  The
idea of handing a disassembler's names and types to a debugger was worked out
and shared by others well before it, and their work is gratefully
acknowledged:

* [DWARF Export](https://github.com/Vector35/binaryninja-api/tree/dev/plugins/dwarf/dwarf_export)
  by Vector 35 ships with Binary Ninja (its *Export as DWARF* command) and
  writes Binary Ninja's types, functions and data variables as DWARF in an
  ELF file.  Its source is part of
  [binaryninja-api](https://github.com/Vector35/binaryninja-api) (MIT); the
  plugin's own crate declares Apache-2.0.  It is the natural choice whenever
  its output covers what you need.
* [syms2elf](https://github.com/danigargu/syms2elf) by Daniel García and
  Jesús Olmos (GPL-3.0) writes the functions IDA Pro or radare2 identified
  into an ELF symbol table; writing recovered names as ELF symbols for other
  tools follows its example.
* [dwarfexport](https://github.com/ALSchwalm/dwarfexport) by ALSchwalm
  (LGPL-2.1) exports names, types and decompiled code from IDA Pro as DWARF
  for GDB.
* [ghidra2dwarf](https://github.com/cesena/ghidra2dwarf) by cesena (MIT)
  brings the same approach to Ghidra.
* [decomp2dbg](https://github.com/mahaloz/decomp2dbg) by Zion Basque
  (BSD-2-Clause) connects GDB to a running decompiler (IDA Pro, Binary Ninja,
  Ghidra, angr-management) and shows its symbols and decompilation live.
* [ret-sync](https://github.com/bootleg/ret-sync) by Alexandre Gazet
  (GPL-3.0; its Binary Ninja plugin MIT) keeps WinDbg, GDB, LLDB, x64dbg and
  other debuggers in step with IDA, Ghidra and Binary Ninja.
* IDA Pro's [Create MAP file](https://docs.hex-rays.com/ida-actions/producemap)
  (Hex-Rays, commercial) writes a program's segments and names as a map file.

Symbol Exporter covers just a part of what these tools offer: it writes a
standalone ELF symbol file with DWARF 4, an MSVC-style linker map and small
GDB and LLDB loader scripts, and it neither follows a live debugging session
nor exports decompiled source.  No code from these projects is used; this
implementation follows the public ELF (System V gABI and processor
supplements), DWARF 4, PE/COFF, Mach-O and Microsoft linker `/MAP`
documentation and the GDB and LLDB manuals.  The DWARF 4 standard (DWARF
Debugging Information Format Committee, GNU Free Documentation License 1.3)
was read as a reference; no text, figure or example from it is reproduced
here.  Symbol Exporter is not affiliated with or endorsed by Vector 35,
Hex-Rays or the authors of the projects above.

## Development

```
python -m pytest
```

The suite runs against a fake `binaryninja` package in
`tests/fake_binaryninja`; when a Binary Ninja installation is found (or
`BN_INSTALL_DIR` points at one), `tests/test_api_conformance.py` checks the
fake's signatures and enum values against the real API sources.

The suite contains:

* known-answer vectors written for this suite: LEB128 boundary values
  derived by hand from the encoding's definition, two hand-assembled DWARF
  units with their abbreviation tables (one with its string table, one with a
  `DW_FORM_indirect` attribute), and hand-assembled ELF32/ELF64 files, linker
  maps and PE, ELF and Mach-O headers built from the format specifications.
  No example, table or file from a specification or another project is
  reproduced; every fixture is generated by the tests;
* round trips of every writer through the matching reader, including the
  whole symbol model (prototypes, scopes, ranges, bindings, labels), every
  type constructor, and types and class members nested in namespaces and
  classes (`DW_AT_specification` definitions);
* a regression test that data symbols at the image base never produce
  allocated sections that overlap the code;
* seeded fuzzing (`random.Random(42)`, at least 2000 inputs per parser) of the
  ELF, DWARF abbreviation, DWARF `.debug_info` and range-list, LEB128, map,
  script and binary-identity parsers, which may only return a result or raise
  their own `ParseError`;
* tests of the readers' hard caps (counts, sizes, nesting depth) and of their
  per-input budgets for work that the input size alone does not bound;
* tests of the Binary Ninja glue code (collection, types, sections, identity,
  rebasing, atomic writes), the command flows and dialogs, settings, plugin
  registration under a random package name, and the `plugin.json` manifest.

Opt-in environment variables:

| Variable | Effect |
| --- | --- |
| `SYMBOL_EXPORTER_PERF` | Also assert the elapsed-time budgets of the performance regression tests (off by default: shared CI runners are too slow for fixed budgets; the tests still run and check their results) |
| `BN_INSTALL_DIR` | Binary Ninja installation for `tests/test_api_conformance.py` (skipped when none is found) |

CI runs the suite on CPython 3.10, 3.11, 3.12 and 3.13 (Linux and Windows).

## License

`.github/workflows/release.yml` is the release workflow from Vector 35's
[sample_plugin](https://github.com/Vector35/sample_plugin) (MIT license),
reproduced as published, with thanks.  Everything else in this repository:
MIT, see [LICENSE](LICENSE).

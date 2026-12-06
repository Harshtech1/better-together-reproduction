# ZIP and GitHub handoff

The exported folder is the clean handoff. The original research checkout and its completed experiment artifacts remain in place.

Send `Better-Together-Professor-Package.zip` and its `.zip.sha256` checksum file. The recipient can check the ZIP, extract it, and follow the root README.

```bash
sha256sum -c Better-Together-Professor-Package.zip.sha256
unzip Better-Together-Professor-Package.zip
cd Better-Together-Professor-Package
python3 tools/verify_package.py
```

The public project is [Harshtech1/better-together-reproduction](https://github.com/Harshtech1/better-together-reproduction). Clone it for the latest source and documentation:

```bash
git clone https://github.com/Harshtech1/better-together-reproduction.git
cd better-together-reproduction
python3 tools/verify_package.py
```

For a browser download, use GitHub's **Code → Download ZIP**. The repository folder name in that archive differs from the separately exported professor package, but the relative run commands are the same. The authors' repository is cited as upstream. Existing attribution and licensing notes remain in `THIRD_PARTY.md`.

The included `.gitignore` excludes data downloads, generated results, local environments and weights while retaining the recipes, protocols, reference workbook and archived trainer source. Review the staged files before publishing. Keep any large trained artifacts in a separate storage/release bundle with their own provenance and checksums.

To build another snapshot from the original research checkout:

```bash
python3 tools/build_professor_package.py --destination ../Better-Together-Professor-Package-v2
```

The exporter uses a source allowlist and verifies historical source hashes. It refuses to overwrite an existing export. Run it from the working Git checkout, which has the full prior result evidence; an extracted source ZIP does not contain that complete research archive.

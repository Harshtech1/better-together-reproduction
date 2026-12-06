# ZIP and GitHub handoff

The exported folder is the clean handoff. The original research checkout and its completed experiment artifacts remain in place.

Send `Better-Together-Professor-Package.zip` and its `.zip.sha256` checksum file. The recipient can check the ZIP, extract it, and follow the root README.

```bash
sha256sum -c Better-Together-Professor-Package.zip.sha256
unzip Better-Together-Professor-Package.zip
cd Better-Together-Professor-Package
python3 tools/verify_package.py
```

For GitHub, create a new repository under your account. Resolve the upstream redistribution permission described in `THIRD_PARTY.md` before making it public. From the exported folder:

```bash
git init -b main
git add .
git status --short
git commit -m "Add Better Together reproduction and extension review package"
```

Then set `origin` to the URL of **your newly created repository** and push `main`. The authors' repository is cited as upstream; do not use it as your publishing destination. No repository was published by the export process.

The included `.gitignore` excludes data downloads, generated results, local environments and weights while retaining the recipes, protocols, reference workbook and archived trainer source. Review the staged files before publishing. Keep any large trained artifacts in a separate storage/release bundle with their own provenance and checksums.

To build another snapshot from the original research checkout:

```bash
python3 tools/build_professor_package.py --destination ../Better-Together-Professor-Package-v2
```

The exporter uses a source allowlist and verifies historical source hashes. It refuses to overwrite an existing export. Run it from the working Git checkout, which has the full prior result evidence; an extracted source ZIP does not contain that complete research archive.

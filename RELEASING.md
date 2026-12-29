# Releasing

Nothing is published automatically. The [Release workflow](.github/workflows/release.yml) is started by hand, and publishing waits for an approval.

## One-time setup

1. Make the repository public. GitHub's approval step may not be available for private ones.
2. In the repository settings, create two environments, `pypi` and `nuget`. On each, add a required reviewer and allow only the `main` branch. Do this before the first publishing run: GitHub creates a missing environment without any protection.
3. On PyPI, add a trusted publisher for the project `qalib-chemometrics`: this repository, workflow `release.yml`, environment `pypi`.
4. On NuGet, add a trusted publishing policy for this repository, workflow `release.yml`, environment `nuget`. In the repository's Actions variables, set `NUGET_USER` to the NuGet user name.
5. Turn on private vulnerability reporting in the repository's security settings. [SECURITY.md](SECURITY.md) relies on it.

Neither site needs a stored password or API key.

## Each release

1. Set the version in `python/src/qalib/__init__.py`, `Qalib.Runtime.csproj` and `CITATION.cff`. Decision D-020 says which number to use.
2. Regenerate the [parity reports](parity/README.md) and read any verdict that changed.
3. Add the changelog entry, and update the status and install sections of the README.
4. Rehearse: run the Release workflow on your branch with `publish` off. (GitHub offers the workflow only once `release.yml` is on `main`, so for the first release, merge before rehearsing.) It runs every test, builds both packages, installs them and tries them.
5. Put the release date in the changelog, as `## 0.1.0 (2027-01-31)`, and merge to `main`.
6. Run the workflow from `main` with `publish` on, then approve the two publishing jobs. A published version can be hidden, but never replaced.
7. Install both packages from PyPI and NuGet on a clean machine and run the README example.
8. Tag the commit (`v0.1.0`) and create a GitHub release with the changelog entry.

If one site succeeds and the other fails, use "Re-run failed jobs" on the same run. It reuses the packages already built.

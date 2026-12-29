# Contributing

Bug reports, questions and corrections to the documentation are welcome. Please open an issue.

## Reporting a wrong number

This is the most useful report of all. Please include:

- what you ran, as a short script if you can, with the versions of Herschel, Python or .NET, and NumPy;
- what you got, what you expected, and where the expected value comes from (a paper, a textbook example, another program);
- data that anyone may see. Simulated spectra are ideal. Please don't post confidential spectra or models.

First check [the design decisions](docs/decisions.md). Programs often differ because of a convention, such as dividing by n or by n − 1, and that page lists the ones Herschel uses.

Report a security problem privately, as described in [SECURITY.md](SECURITY.md).

## Changing the code

Open an issue before starting on anything larger than a small fix, so we can agree on the approach.

- **Work from the literature.** Every method is written from published papers and books, which its theory page cites. Don't copy or translate code from other programs, whatever their licence. Running them to compare results is fine.
- **Record choices.** A change that alters a number, a file or the API needs an entry in the decisions log.
- **Keep both runtimes equal.** A change to how models are applied goes into Python and C#, with shared test files in `golden/`.
- **Add a test** that fails without your change.

Run the checks before opening a pull request:

```
pip install -e "./python[dev]"
cd python && ruff check src tests tools && pytest
cd ../dotnet && dotnet test Herschel.sln
```

Contributions are accepted under the project's licence, [Apache-2.0](LICENSE), as its section 5 describes.

# Security

Please report security problems privately: on the repository's **Security** tab, choose **Report a vulnerability**. Don't open a public issue.

Include the version, whether it is the Python or the C# runtime, and a file or script that shows the problem.

## What counts

Model files may come from someone else, so the readers are written to refuse a bad file with a documented error. Please report a model file that:

- runs code, or reads or writes anything outside itself;
- crashes a runtime, or makes it hang or use memory out of proportion to the file's size;
- is accepted by one runtime and refused by the other.

## What a model file does not prove

The checksum in a model file shows that the file is intact. It does not show who made it: anyone can change a model and compute a new checksum. Use model files only from sources you trust.

## Supported versions

Fixes go into the latest release.

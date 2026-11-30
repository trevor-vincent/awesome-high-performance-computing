# Contributing

Thanks for helping improve this list.
Submissions are welcome, but the list is curated: not every project or link will be accepted.

## What belongs here

A resource should be directly relevant to high performance computing and useful to someone working in the field.
That includes software, hardware, vendors, books, courses, papers, talks, and communities.

## Inclusion criteria for software and tools

A project should meet all of the following before it is added:

- **Working**: the project is publicly available and works as described; there is no minimum age.
- **Usable**: it has documentation that explains what it does and how to install and run it.
- **Licensed**: it has a clear licence, or for commercial products, clear terms of use.

Nice to have, but not required:

- **Used by others**: some evidence of use beyond the author, such as issues or contributions from other people, citations, distribution packages, or stars.

Projects that do not yet meet the required criteria are welcome to be resubmitted later.

## Disclosure

Being open about your relationship to a submission helps review go faster.
Neither of these is a reason for rejection.

- **Affiliation**: say so if you are the author of, employed by, or otherwise affiliated with the project or vendor you are adding.
- **AI-generated projects**: projects written substantially by AI coding tools are welcome.
  Say so in the pull request and add the `AI-generated` tag to the entry, as described below.
  The tag applies to software only, not to other resources such as articles, talks, or podcasts.

## Formatting an entry

- One resource per pull request, unless the resources are closely related.
- Check that the resource is not already listed.
- Put the entry in the most specific section that fits.
  If the section is in alphabetical order, keep it that way; otherwise add the entry at the end.
- Match the format of the entries around it.
  Most sections use:

  ```markdown
  - [Name](https://example.com) - One sentence describing what it is.
  ```

  The Cloud > Vendors section uses:

  ```markdown
  - [Name - short description of the offering](https://example.com)
  ```

- Keep descriptions short, factual, and free of marketing language.
- If the project was written substantially by AI coding tools, add the `AI-generated` tag at the end of the entry:

  ```markdown
  - [Name](https://example.com) - One sentence describing what it is. `AI-generated`
  ```

## Opening the pull request

- Use a title of the form `Add <name>`.
- Fill in the pull request template, including the disclosure checkboxes.
- Rebase on the latest `main` if your branch has conflicts.

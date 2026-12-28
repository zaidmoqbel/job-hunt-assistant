# Privacy policy: job-hunt

_Last updated: 27 December 2026_

`job-hunt` is a personal, non-commercial tool. Its developer runs it on their own computer to find job postings in their own Gmail inbox. It is not a public service and has no other users. Anyone who runs a copy of this code uses their own Google project and their own computer, and none of their data reaches the developer.

## What it reads
With permission, it uses **read-only** access to Gmail (`gmail.readonly`). It searches only for job alert emails: those from LinkedIn's job alert address, or with the label `job-alerts`. It cannot send, change or delete email.

## What it stores
Everything is stored on the user's own computer:
- From each alert: job title, company, location, workplace type, a link to the posting, any job description, and the email's ID.
- The automation tool (n8n) keeps a history of its runs, which can include the content of those alert emails, until its cleanup removes it.
- The Google access token, encrypted by n8n.

## How it is used and shared
- Jobs are compared with the user's CV by an AI model running on the same computer. Gmail data is not sent to any online AI service and is not used to train AI models.
- Details of matching jobs and prepared applications (cover letter and form answers) are sent to the user's own private Telegram chat, so Telegram processes those messages. If the user sends their CV or form answers to the bot, Telegram processes them too; the answers and a reference to the CV file are stored in the local database.
- Data is not sold, used for advertising, or shared with anyone else.

The use of information received from Google APIs adheres to the [Google API Services User Data Policy](https://developers.google.com/terms/api-services-user-data-policy), including the Limited Use requirements.

## Removing access and data
Access can be removed at any time at <https://myaccount.google.com/permissions>. Deleting the application's local database and n8n data removes everything it stored.

## Contact
Open an issue at <https://github.com/zaidmoqbel/job-hunt-assistant/issues>.

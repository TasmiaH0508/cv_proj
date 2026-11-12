# cv_proj


- Idea: do a ASL detection project, where only one word is deetected and its meaning is displayed
- will require mosse
- pipeline: 


End points
| User action              | API endpoint                    | Method |
|--------------------------|---------------------------------|--------|
| Start recording         | `/recordings/start`                  | `POST` |
| Stop recording           | `/recordings/{recording_id}/stop` | `POST` |
| Get prediction           | `/recordings/{recording_id}/prediction` | `GET` |

Another endpoint will be added if generating predictions take a long time
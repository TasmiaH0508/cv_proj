# cv_proj


- Idea: do a ASL detection project, where only one word is deetected and its meaning is displayed
- will require mosse
- pipeline: 


stopped here: https://fastapi.tiangolo.com/tutorial/body/

End points
| User action              | API endpoint              | Method |
|--------------------------|---------------------------|--------|
| Upload a video           | `/videos`                 | `POST` |
| Start video processing   | `/videos/{video_id}/process` | `POST` |
| Get prediction result    | `/videos/{video_id}/prediction` | `GET`  |

Another endpoint will be added if generating predictions take a long time
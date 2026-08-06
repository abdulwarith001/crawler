import {
  StackUser,
  StackComment,
  StackAnswer,
} from '../types/index.js';

/**
 * QAClassifier Subsystem:
 * Separates accepted answers from community answers, maps author profile info,
 * and extracts nested comments from raw Stack Exchange API payloads.
 */
export class QAClassifier {
  /**
   * Helper to format raw Stack Exchange owner object into StackUser.
   */
  public parseUser(ownerObj: any): StackUser | undefined {
    if (!ownerObj) return undefined;
    return {
      id: ownerObj.user_id || ownerObj.id,
      name: ownerObj.display_name || ownerObj.name || 'Anonymous',
      reputation: ownerObj.reputation || 0,
      profileUrl: ownerObj.link || ownerObj.profileUrl,
    };
  }

  /**
   * Helper to format raw comment object into StackComment.
   */
  public parseComment(commentObj: any): StackComment {
    const creationDate = commentObj.creation_date
      ? new Date(commentObj.creation_date * 1000).toISOString()
      : commentObj.createdAt || new Date().toISOString();

    return {
      id: commentObj.comment_id || commentObj.id || Math.floor(Math.random() * 1000000),
      text: commentObj.body || commentObj.text || '',
      score: commentObj.score || 0,
      owner: this.parseUser(commentObj.owner),
      createdAt: creationDate,
    };
  }

  /**
   * Helper to format raw answer object into StackAnswer.
   */
  public parseAnswer(answerObj: any): StackAnswer {
    const creationDate = answerObj.creation_date
      ? new Date(answerObj.creation_date * 1000).toISOString()
      : answerObj.createdAt || new Date().toISOString();

    const comments: StackComment[] = Array.isArray(answerObj.comments)
      ? answerObj.comments.map((c: any) => this.parseComment(c))
      : [];

    return {
      id: answerObj.answer_id || answerObj.id || Math.floor(Math.random() * 1000000),
      body: answerObj.body || '',
      score: answerObj.score || 0,
      isAccepted: Boolean(answerObj.is_accepted || answerObj.isAccepted),
      owner: this.parseUser(answerObj.owner),
      createdAt: creationDate,
      comments,
    };
  }

  /**
   * Separates accepted answer vs community answers and extracts comments.
   */
  public classifyAnswersAndComments(rawQuestion: any): {
    acceptedAnswer: StackAnswer | null;
    answers: StackAnswer[];
    allComments: StackComment[];
  } {
    let acceptedAnswer: StackAnswer | null = null;
    const answers: StackAnswer[] = [];
    const allComments: StackComment[] = [];

    // 1. Extract question comments
    if (Array.isArray(rawQuestion.comments)) {
      for (const c of rawQuestion.comments) {
        allComments.push(this.parseComment(c));
      }
    }

    // 2. Extract answers
    if (Array.isArray(rawQuestion.answers)) {
      for (const ans of rawQuestion.answers) {
        const parsedAns = this.parseAnswer(ans);

        // Collect answer comments into allComments as well
        allComments.push(...parsedAns.comments);

        if (parsedAns.isAccepted && !acceptedAnswer) {
          acceptedAnswer = parsedAns;
        } else {
          answers.push(parsedAns);
        }
      }
    }

    return {
      acceptedAnswer,
      answers,
      allComments,
    };
  }
}

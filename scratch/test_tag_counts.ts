import axios from 'axios';

async function checkTag(tag: string, minScore: number) {
  try {
    const url = `https://api.stackexchange.com/2.3/questions?site=stackoverflow&tagged=${tag}&pagesize=100&sort=votes&order=desc&min=${minScore}&filter=total`;
    const res = await axios.get(url, { headers: { 'Accept-Encoding': 'gzip' } });
    console.log(`Tag: ${tag} | minScore >= ${minScore} -> Total matching questions: ${res.data.total}`);
  } catch (e: any) {
    console.log(`Error checking ${tag}: ${e.message}`);
  }
}

async function run() {
  await checkTag('flutter', 3);
  await checkTag('flutter', 1);
  await checkTag('flutter', 0);
  await checkTag('react-native', 3);
  await checkTag('react-native', 1);
}

run();

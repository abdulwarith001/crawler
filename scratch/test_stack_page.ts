import axios from 'axios';

async function testWithFilter(useMin: boolean) {
  const defaultFilter = '!.JVKLOvYtON4yuITFg325HDMLJ.k1';
  const url = `https://api.stackexchange.com/2.3/questions`;
  
  const params: any = {
    site: 'stackoverflow',
    tagged: 'flutter',
    page: 1,
    pagesize: 100,
    sort: 'votes',
    order: 'desc',
    filter: defaultFilter,
  };
  if (useMin) {
    params.min = 3;
  }

  const res = await axios.get(url, { params, headers: { 'Accept-Encoding': 'gzip' } });
  console.log(`useMin=${useMin} -> items=${res.data.items?.length}, has_more=${res.data.has_more}`);
}

async function run() {
  await testWithFilter(true);
  await testWithFilter(false);
}

run();

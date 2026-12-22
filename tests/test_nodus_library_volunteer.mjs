import assert from 'node:assert/strict';
import {NodusLibraryVolunteer,decodeLibraryWork,encodeLibraryOutputs} from '../examples/meowdoku/web/nodus_library_volunteer.js';

const dataView=b=>new DataView(b.buffer,b.byteOffset,b.byteLength);
const u64=(d,o,n)=>d.setBigUint64(o,BigInt(n),true);
function nativeWork(id,program,card) {
  // WRK1, no puts, one U64[1] input, no outputs.
  const b=new Uint8Array(84),d=dataView(b);
  d.setUint32(0,0x314b5257,true);u64(d,4,id);u64(d,12,program);u64(d,20,card);
  u64(d,28,0);u64(d,36,1);d.setUint32(44,14,true);d.setUint32(48,1,true);
  u64(d,52,1);u64(d,60,8);u64(d,68,17);u64(d,76,0);return b;
}
function control(kind,loan,value=0n) {
  const b=new Uint8Array(256),d=dataView(b);
  d.setUint32(0,0x314b4c4e,true);d.setUint16(4,5,true);d.setUint32(12,72,true);
  d.setUint32(16,0x31434e4e,true);d.setUint32(20,kind,true);
  loan.forEach((n,i)=>u64(d,24+i*8,n));u64(d,80,value);return b;
}
function bulk(kind,id,offset,total,payload) {
  const b=new Uint8Array(40+payload.length),d=dataView(b);
  d.setUint32(0,0x31424c4e,true);d.setUint16(4,kind,true);u64(d,8,id);u64(d,16,offset);u64(d,24,total);
  d.setUint32(32,payload.length,true);b.set(payload,40);return b;
}
function descriptor(kind,id){const b=new Uint8Array(16),d=dataView(b);d.setUint32(0,0x31595442,true);d.setUint32(4,kind,true);u64(d,8,id);return b;}
class MockSocket extends EventTarget {
  constructor(){super();this.sent=[];this.readyState=1;this.bufferedAmount=0;}
  send(value){this.sent.push(value.slice());}
  open(){this.dispatchEvent(new Event('open'));}
  message(bytes){this.dispatchEvent(new MessageEvent('message',{data:bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.byteLength)}));}
  close(){this.readyState=3;}
}

const id=9007199254740999n,program=51n,card=31n,account=42n,generation=7n;
const input=nativeWork(id,program,card),decoded=decodeLibraryWork(input);
assert.equal(decoded.id,id);assert.equal(decoded.inputs[0].dtype,14);assert.equal(dataView(decoded.inputs[0].bytes).getBigUint64(0,true),17n);
assert.throws(()=>decodeLibraryWork(input.subarray(0,80)));
const outputBytes=new Uint8Array(8);u64(dataView(outputBytes),0,51);
const output=encodeLibraryOutputs({id,status:0,rowOutput:{dtype:14,shape:[1n],bytes:outputBytes},elapsedMs:1.25});
assert.equal(dataView(output).getUint32(0,true),0x3154554f);assert.equal(dataView(output).getBigUint64(4,true),id);
assert.equal(dataView(output).getBigUint64(output.length-8,true),1250000n);

let calls=0,receipt=null;const progress=[];
const volunteer=new NodusLibraryVolunteer({controlUrl:'wss://fixture/control',bulkUrl:'wss://fixture/bulk',controlTicket:new Uint8Array(128),bulkTicket:new Uint8Array(128),account,program,WebSocketClass:MockSocket,
  execute(item){calls++;const bytes=new Uint8Array(8);u64(dataView(bytes),0,dataView(item.inputs[0].bytes).getBigUint64(0,true)*3n);return {rowOutput:{dtype:14,shape:[1n],bytes}};},
  onReceipt(value){receipt=value;},onProgress(value){progress.push(value);},onError(error){throw error;}});
volunteer.control.open();volunteer.bulk.open();
assert.equal(volunteer.control.sent[0].length,128);assert.equal(volunteer.bulk.sent[0].length,128);
const loan=[id,card,program,id,generation,account,30000n];
volunteer.control.message(control(1,loan));
assert.equal(dataView(volunteer.control.sent[1]).getUint32(20,true),2);
volunteer.bulk.message(bulk(1,1n,0,input.length,descriptor(7,id)));
volunteer.bulk.message(bulk(2,1n,0,input.length,input.subarray(0,16)));
volunteer.bulk.message(bulk(2,1n,16,input.length,input.subarray(16)));
volunteer.bulk.message(bulk(3,1n,input.length,input.length,new Uint8Array()));
await new Promise(resolve=>setTimeout(resolve,0));
assert.equal(calls,1);assert.equal(volunteer.bulk.sent.length,4);assert.equal(dataView(volunteer.control.sent[2]).getUint32(20,true),3);
assert.equal(dataView(volunteer.bulk.sent[1]).getUint32(44,true),8);
assert.equal(dataView(volunteer.bulk.sent[2]).getUint32(40,true),0x3154554f);
assert.equal(dataView(volunteer.bulk.sent[2]).getBigUint64(40+44,true),51n);
assert.equal(receipt,null);volunteer.control.message(control(4,[0n,0n,0n,0n,generation,account,0n],1n));
assert.deepEqual(receipt,{id,accepted:true});volunteer.close();
assert.deepEqual(progress.map(p=>p.stage),['loan','receiving','receiving','receiving','rendering','returning','settling']);
assert.deepEqual(progress.filter(p=>p.stage==='receiving').map(p=>[p.bytes,p.total]),[[0,input.length],[16,input.length],[input.length,input.length]]);
console.log('Nodus browser volunteer wire, exact 64-bit identity, typed output and native settlement passed.');
